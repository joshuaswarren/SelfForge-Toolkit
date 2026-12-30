"""Tests for scripts/gen6_pipeline.py: the Stage-0 -> post-run handoff.

Preflight checks are tested as pure functions (injected mounts / env /
nvidia-smi stubs); the chain runner is exercised end-to-end with stub
commands (true/false), stub receipt JSON, and fixture merged dirs.
"""
from datetime import date
from decimal import Decimal
import json
import os
import shlex
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import gen6_pipeline as gp
import promote_flagship as pf  # the G43 promo gate its promote step runs
import release_tag  # the G43 promotion gate + release tag its release steps run

HONEST = {"model": "35B", "candidate_score": 81.5, "coding_canary": 48, "prefix_leaks": 0}
# Inside the Fireworks promo; the release tests pin the clock here.
BEFORE_PROMO = date(2027, 1, 6)

MOUNTS = """\
proc /proc proc rw 0 0
/dev/sda1 / ext4 rw 0 0
/dev/sdb1 /mnt/offload ext4 rw 0 0
"""


def _args(tmp_path, **kw):
    """Namespace mimicking parsed argv for the pieces main() needs."""
    import argparse
    a = argparse.Namespace(
        ttsp_gate=tmp_path / "gate.json", wait_gate=False,
        gate_poll_sec=1, gate_timeout_sec=1,
        corpus=tmp_path / "corpus", work_root=tmp_path / "work",
        run_dir=None, model="base", hf_repo="org/Gen6",
        min_replay_frac=0.30, harbor_root=None,
        gpu_need_mb=110000, disk_need_gb=1.0, allow_root_disk=True,
        skip_gpu_check=True, check_hf_online=False,
        skip_stage1=False, gguf=False,
        llama_bin=tmp_path / "llama", mlx=False, mlx_cmd="",
        eval_cmds=[], serve_port=8100, upload=False, upload_cmd="",
        stage1_cmd="", stage2_cmd="", stage2_lt2=True,
        stage2_maple=True, stage2_crossdlm=True, step_timeout=60,
        force=False, dryrun=False,
        flagship_repo=gp.DEFAULT_FLAGSHIP_REPO, promote_flagship=False,
        paid_fallback_usd=None, release_receipt=None, incumbent_score=None,
        release_model=None, release_tag=None)
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def _corpus(tmp_path):
    """A corpus the real check-corpus passes: 7/11 rows replay-tagged,
    zero banned assistant code blocks."""
    c = tmp_path / "corpus"
    c.mkdir(exist_ok=True)
    def row(rp):
        return json.dumps({
            "messages": [{"role": "user", "content": "u"},
                         {"role": "assistant", "content": "print(1)"}],
            "replay": rp})
    (c / "train.jsonl").write_text(
        "\n".join(row(i < 7) for i in range(10)) + "\n")
    (c / "rl_prompts.jsonl").write_text(row(False) + "\n")
    return c


def _gate(tmp_path, passing=True):
    """Minimal self-consistent ttsp-gate/1 receipt."""
    g = tmp_path / "gate.json"
    if g.exists():
        return g
    g.write_text(json.dumps({
        "schema": "ttsp-gate/1",
        "verdict": "PASS" if passing else "FAIL",
        "base_ppl": 2.0, "tuned_ppl": 1.0,
        "checks": [{"check": "synthetic", "ok": passing}]}))
    return g


def _release(tmp_path, **change):
    """The promotion gate's evidence for a candidate that clears every check."""
    receipt = tmp_path / "eval.json"
    receipt.write_text(json.dumps(HONEST | change))
    return dict(release_receipt=receipt, incumbent_score=Decimal("81"),
                release_model="35B", release_tag="gen8.3")


def _merged(tmp_path, processor=True, tok_class="TokenizersBackend"):
    m = tmp_path / "run" / "merged"
    m.mkdir(parents=True)
    (m / "config.json").write_text("{}")
    (m / "model.safetensors").write_text("x")
    if processor:
        for f in gp.PROC_CONFIGS:
            (m / f).write_text("{}")
    (m / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": tok_class}))
    return m


# ---------------- preflight: disk / mount guard ----------------

def test_mountpoint_longest_prefix():
    ms = gp._mounts(MOUNTS)
    assert gp.mountpoint_of(Path("/mnt/offload/x/y"), ms) == "/mnt/offload"
    assert gp.mountpoint_of(Path("/home/u/w"), ms) == "/"
    assert gp.mountpoint_of(Path("/mnt/offload"), ms) == "/mnt/offload"


def test_check_disk_refuses_root_mount(tmp_path):
    ms = gp._mounts(MOUNTS)
    ok, msg = gp.check_disk(tmp_path, 0.1, mounts=ms, allow_root=False)
    # tmp_path lives on / here -> refused without the dev flag
    assert ok is False and "ROOT filesystem" in msg
    ok2, _ = gp.check_disk(tmp_path, 0.1, mounts=ms, allow_root=True)
    assert ok2 is True


def test_check_disk_refuses_tiny_free(tmp_path):
    ok, msg = gp.check_disk(tmp_path, 9e9, allow_root=True)
    assert ok is False and "free space" in msg


def test_check_disk_offload_mount_not_refused(tmp_path):
    # simulate a non-root mount entry for tmp_path so statvfs runs for
    # real while the root-mount refusal stays covered elsewhere.
    (tmp_path / "sub").mkdir()
    ms = [(str(tmp_path), "dev"), *gp._mounts(MOUNTS)]
    ok, _ = gp.check_disk(tmp_path / "sub", 0.001, mounts=ms,
                          allow_root=False)
    assert ok is True


# ---------------- preflight: gpu / hf / tools / corpus ----------------

def test_check_gpu_no_smi():
    ok, msg = gp.check_gpu(1, which=lambda n: None)
    assert ok is False and "no GPU" in msg


def test_check_gpu_vram_floor():
    class R:
        returncode = 0
        stdout = "140000\n"
        stderr = ""
    ok, _ = gp.check_gpu(100000, which=lambda n: "/usr/bin/nvidia-smi",
                         run=lambda *a, **k: R())
    assert ok is True
    ok2, msg = gp.check_gpu(200000, which=lambda n: "/usr/bin/nvidia-smi",
                            run=lambda *a, **k: R())
    assert ok2 is False and "< required" in msg


def test_check_gpu_unified_memory_na():
    """GB10/Spark hosts report [N/A] for memory.free: warn, not refuse."""
    class R:
        returncode = 0
        stdout = "[N/A]\n"
        stderr = ""
    ok, msg = gp.check_gpu(999999, which=lambda n: "/usr/bin/nvidia-smi",
                           run=lambda *a, **k: R())
    assert ok is True and "unified memory" in msg


def test_hf_token_sources(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN_FILE", raising=False)
    tokdir = tmp_path / ".cache/huggingface"
    tokdir.mkdir(parents=True)
    (tokdir / "token").write_text("hf_x\n")
    assert gp.hf_token(home=tmp_path) == "hf_x"
    monkeypatch.setenv("HF_TOKEN", "hf_y")
    assert gp.hf_token(home=tmp_path) == "hf_y"


def test_check_hf_auth_missing_and_present(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN_FILE", raising=False)
    # hf_token's last resort is ~/.cache/huggingface/token - isolate HOME so
    # a dev box's real token cannot leak into the "missing" case.
    monkeypatch.setenv("HOME", str(tmp_path))
    ok, msg = gp.check_hf_auth(token=None)
    assert ok is False and "no HF token" in msg
    ok2, _ = gp.check_hf_auth(token="hf_x")
    assert ok2 is True


def test_check_corpus_shape(tmp_path):
    ok, msg = gp.check_corpus_shape(tmp_path / "nope")
    assert ok is False
    c = _corpus(tmp_path)
    ok2, _ = gp.check_corpus_shape(c)
    assert ok2 is True


# ---------------- merged check ----------------

def test_verify_merged_missing_dir_fails_closed(tmp_path):
    probs = gp.verify_merged(tmp_path / "run" / "merged")
    assert probs and "fail-closed" in probs[0]


def test_verify_merged_missing_processor_configs(tmp_path):
    m = _merged(tmp_path, processor=False)
    probs = gp.verify_merged(m)
    assert any("preprocessor_config.json" in p for p in probs)


def test_verify_merged_clean(tmp_path):
    m = _merged(tmp_path)
    assert gp.verify_merged(m) == []


def test_repair_tokenizer_restores_remote_class(tmp_path):
    m = _merged(tmp_path, tok_class="TokenizersBackend")
    assert gp.repair_tokenizer(m) is True
    c = json.loads((m / "tokenizer_config.json").read_text())
    assert c["tokenizer_class"] == "Qwen4Tokenizer"
    assert c["auto_map"]["AutoTokenizer"] == [
        "tokenization_qwen4.Qwen4Tokenizer", None]
    assert gp.repair_tokenizer(m) is False  # idempotent


def test_run_merged_check_repairs_and_passes(tmp_path):
    _merged(tmp_path)
    ok, probs = gp._run_merged_check(tmp_path / "run",
                                     tmp_path / "mc.log")
    assert ok and probs == []
    c = json.loads((tmp_path / "run/merged/tokenizer_config.json")
                   .read_text())
    assert c["tokenizer_class"] == "Qwen4Tokenizer"


def test_run_merged_check_fails_closed(tmp_path):
    (tmp_path / "run").mkdir()
    ok, probs = gp._run_merged_check(tmp_path / "run",
                                     tmp_path / "mc.log")
    assert ok is False and probs


# ---------------- plan + runner ----------------

def _full_stub_args(tmp_path, **kw):
    """Args for a real main() run with all exec steps stubbed."""
    _corpus(tmp_path)
    _gate(tmp_path)
    base = dict(
        corpus=tmp_path / "corpus", work_root=tmp_path / "work",
        model="base", ttsp_gate=tmp_path / "gate.json",
        stage1_cmd="true", stage2_cmd="true",
        gguf=False, upload=False, upload_cmd="true",
        eval_cmds=[], skip_gpu_check=True, allow_root_disk=True,
        disk_need_gb=1.0)
    base.update(kw)
    return base


BOOL_NEG = {"gguf", "upload", "stage2_lt2", "stage2_maple",
            "stage2_crossdlm"}  # BooleanOptionalAction flags
FLAG_NAME = {"eval_cmds": "eval-cmd"}


def _argv(d):
    out = []
    for k, v in d.items():
        flag = "--" + FLAG_NAME.get(k, k.replace("_", "-"))
        if isinstance(v, bool):
            if v:
                out.append(flag)
            elif k in BOOL_NEG:
                out.append("--no-" + k.replace("_", "-"))
        elif isinstance(v, list):
            for x in v:
                out += [flag, str(x)]
        elif v is not None and v != "":
            out += [flag, str(v)]
    return out


def test_main_full_stub_chain_passes(tmp_path):
    _merged(tmp_path)
    d = _full_stub_args(tmp_path, run_dir=tmp_path / "run")
    assert gp.main(_argv(d)) == 0
    hand = tmp_path / "work" / "handoff"
    recs = {p.stem: json.loads(p.read_text())
            for p in hand.glob("*.json")}
    for step in ("stage0_gate", "corpus_gate", "stage1_sft",
                     "stage2_rl", "merged_check"):
        assert recs[step]["ok"] is True


def test_main_gate_failure_aborts_chain(tmp_path):
    _gate(tmp_path, passing=False)
    d = _full_stub_args(tmp_path)
    rc = gp.main(_argv(d))
    assert rc == 44
    hand = tmp_path / "work" / "handoff"
    assert json.loads((hand / "stage0_gate.json").read_text())["ok"] is False
    assert not (hand / "stage1_sft.json").exists()  # never reached


def test_main_step_failure_aborts_after_receipt(tmp_path):
    d = _full_stub_args(tmp_path, stage1_cmd="false")
    rc = gp.main(_argv(d))
    assert rc == 44
    hand = tmp_path / "work" / "handoff"
    assert json.loads((hand / "stage1_sft.json").read_text())["rc"] != 0
    assert not (hand / "stage2_rl.json").exists()


def test_main_preflight_refuses_no_token(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN_FILE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "nohome"))
    d = _full_stub_args(tmp_path, upload=True)
    assert gp.main(_argv(d)) == 44
    # nothing ran: no receipts dir
    assert not (tmp_path / "work" / "handoff" / "stage0_gate.json").exists()


def test_main_restart_skips_ok_receipts(tmp_path):
    _merged(tmp_path)
    d = _full_stub_args(tmp_path, run_dir=tmp_path / "run")
    argv = _argv(d)
    assert gp.main(argv) == 0
    # poison the recorded cmd; a skip proves the receipt is honored
    rp = tmp_path / "work" / "handoff" / "stage1_sft.json"
    rec = json.loads(rp.read_text())
    rec["cmd"] = "false"
    rp.write_text(json.dumps(rec))
    d2 = dict(d, stage1_cmd="false")
    assert gp.main(_argv(d2)) == 0


def test_main_skip_stage1_writes_skip_receipt(tmp_path):
    _merged(tmp_path)
    d = _full_stub_args(tmp_path, run_dir=tmp_path / "run",
                        skip_stage1=True)
    assert gp.main(_argv(d)) == 0
    rec = json.loads((tmp_path / "work" / "handoff" /
                      "stage1_sft.json").read_text())
    assert rec["skipped"] is True


def test_dryrun_prints_plan_and_preflight(tmp_path, capsys):
    d = _full_stub_args(tmp_path, dryrun=True, eval_cmds=["echo {port}"])
    assert gp.main(_argv(d)) == 0
    out = capsys.readouterr().out
    assert "[preflight]" in out
    assert "stage1_sft" in out and "stage2_rl" in out
    assert "echo" in out


def test_default_stage2_cmd_carries_iclr_module_flags(tmp_path):
    # the live Stage-2 runner must invoke the merged ICLR-2027 module
    # legs, not sit beside them
    steps = gp.build_plan(_args(tmp_path))
    s2 = next(s for s in steps if s["name"] == "stage2_rl")
    for flag in ("--lt2", "--maple", "--crossdlm"):
        assert flag in s2["cmd"]


def test_stage2_module_flags_can_be_disabled(tmp_path):
    steps = gp.build_plan(_args(tmp_path, stage2_lt2=False,
                                stage2_maple=False,
                                stage2_crossdlm=False))
    s2 = next(s for s in steps if s["name"] == "stage2_rl")
    for flag in ("--lt2", "--maple", "--crossdlm"):
        assert flag not in s2["cmd"]


def test_custom_stage2_cmd_ignores_module_flags(tmp_path):
    steps = gp.build_plan(_args(tmp_path, stage2_cmd="echo custom"))
    s2 = next(s for s in steps if s["name"] == "stage2_rl")
    assert s2["cmd"] == "echo custom"


def test_dryrun_reports_failing_checks_without_refusing(tmp_path, capsys,
                                                      monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN_FILE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "nohome"))
    d = _full_stub_args(tmp_path, dryrun=True, upload=True)
    assert gp.main(_argv(d)) == 0
    assert "would refuse" in capsys.readouterr().out


def test_wait_gate_timeout(tmp_path):
    assert gp.wait_for_gate(tmp_path / "never.json", 1, 0) is False


def test_wait_gate_permission_denied(tmp_path):
    """An unreadable gate path polls rather than crashing."""
    g = tmp_path / "secret" / "gate.json"
    g.parent.mkdir()
    g.parent.chmod(0)
    try:
        assert gp.wait_for_gate(g, 1, 0) is False
    finally:
        g.parent.chmod(0o755)


def test_upload_requires_repo(tmp_path):
    d = _full_stub_args(tmp_path, upload=True, hf_repo=None,
                        upload_cmd=None)
    with pytest.raises(SystemExit):
        gp.main(_argv(d))


PROMOTING = dict(upload=True, gguf=True, mlx=True, promote_flagship=True)


def _hf_cli_on_path(tmp_path, monkeypatch):
    """The upload leg's preflight wants an ``hf`` executable; the upload step
    itself is stubbed, so a no-op on PATH is all it needs."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    hf = bin_dir / "hf"
    hf.write_text("#!/bin/sh\nexit 0\n")
    hf.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")


def _release_steps(steps):
    return [s["name"] for s in steps if s["name"] in ("promotion_gate", "promote_flagship", "release_tag")]


def test_plan_gates_then_promotes_then_tags_with_the_release_evidence(tmp_path):
    """G43: the promotion gate runs before the flagship repo is touched and the
    release tag after promote_flagship, all three over the same evidence."""
    steps = gp.build_plan(_args(tmp_path, **PROMOTING, flagship_repo="org/flagship", **_release(tmp_path)))
    assert _release_steps(steps) == ["promotion_gate", "promote_flagship", "release_tag"]
    names = [s["name"] for s in steps]
    assert names.index("upload") < names.index("promotion_gate") < names.index("release_tag")
    gate, promo, tag = (next(s for s in steps if s["name"] == n) for n in _release_steps(steps))
    assert gate["kind"] == "gate" and "release_tag.py plan" in gate["cmd"]
    assert tag["kind"] == "exec" and "release_tag.py publish" in tag["cmd"]
    for cmd in (gate["cmd"], tag["cmd"]):
        for fragment in ("--model 35B", "--receipt " + shlex.quote(str(tmp_path / "eval.json")),
                         "--incumbent-score 81", "--repo org/flagship", "--tag gen8.3"):
            assert fragment in cmd
    assert "promote_flagship.py" in promo["cmd"]
    assert "org/flagship" in promo["cmd"]
    assert "--local-file" in promo["cmd"]
    assert "--local-mlx-dir" in promo["cmd"]


@pytest.mark.parametrize("missing", ["release_receipt", "incumbent_score", "release_model", "release_tag"])
def test_promotion_without_the_gate_evidence_plans_no_release(tmp_path, missing):
    """G43: omitting one input is how a gate gets bypassed, so each one alone
    removes every release step and fails the release-evidence preflight check."""
    evidence = _release(tmp_path)
    evidence.pop(missing)
    a = _args(tmp_path, **PROMOTING, **evidence)
    assert _release_steps(gp.build_plan(a)) == []
    ok, message = gp.check_release_evidence(a)
    assert ok is False
    assert "--" + missing.replace("_", "-") in message
    assert "no HF release without the promotion gate" in message


def test_no_promotion_needs_no_evidence(tmp_path):
    a = _args(tmp_path, upload=True, gguf=True, promote_flagship=False)
    assert gp.build_plan(a) and _release_steps(gp.build_plan(a)) == []
    a = _args(tmp_path, upload=False, gguf=True, promote_flagship=True)
    assert _release_steps(gp.build_plan(a)) == []
    a = _args(tmp_path, upload=True, gguf=False, mlx=False, promote_flagship=True)
    assert _release_steps(gp.build_plan(a)) == []


def test_plan_passes_the_paid_fallback_to_every_gate(tmp_path):
    """G43: every release step refuses a release after the Fireworks promo
    without a $0 paid fallback, so the pipeline must be able to declare one."""
    for paid in (None, Decimal("0")):
        steps = gp.build_plan(_args(tmp_path, **PROMOTING, paid_fallback_usd=paid, **_release(tmp_path)))
        cmds = {s["name"]: s["cmd"] for s in steps if s["name"] in _release_steps(steps)}
        for cmd in cmds.values():
            assert ("--paid-fallback-usd 0" in cmd) is (paid is not None)


@pytest.mark.parametrize("cost, promote_rc, gate_rc", [
    ("0.0", 0, 0), ("0." + "0" * 323 + "1", 2, 1)])
def test_plan_forwards_the_paid_fallback_exactly_as_parsed(tmp_path, capsys, cost, promote_rc, gate_rc):
    """Run the planned steps offline after the cutoff: both CLI parsers keep
    the amount exactly, promote_flagship.py refuses a non-zero fallback (2)
    and the promotion gate holds it (1)."""
    d = _full_stub_args(tmp_path, upload=True, gguf=True, dryrun=True, paid_fallback_usd=cost,
                        **_release(tmp_path))
    assert gp.main(_argv(d)) == 0
    plan = capsys.readouterr().out.splitlines()
    promo = next(line for line in plan if "promote_flagship.py" in line)
    args = shlex.split(promo.split("promote_flagship.py ", 1)[1])
    assert args[args.index("--paid-fallback-usd") + 1] == cost
    assert pf.main(["--dryrun", *args], today=date(2027, 1, 8)) == promote_rc
    gate = next(line for line in plan if "release_tag.py plan" in line)
    args = shlex.split(gate.split("release_tag.py ", 1)[1])
    assert args[args.index("--paid-fallback-usd") + 1] == cost
    assert release_tag.main(args, today=date(2027, 1, 8)) == gate_rc


def test_main_plans_the_gated_release_with_the_evidence(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test-token")
    d = _full_stub_args(tmp_path, upload=True, gguf=True, dryrun=True, **_release(tmp_path))
    assert gp.main(_argv(d)) == 0
    out = capsys.readouterr().out
    assert "release_tag.py plan" in out and "promote_flagship.py" in out and "release_tag.py publish" in out
    assert "[preflight] ok   release-evidence: " in out


def test_main_refuses_to_promote_without_the_gate_evidence(tmp_path, capsys, monkeypatch):
    """G43: a real run with --upload and no receipt refuses up front, before
    step one; the dry run reports the same check without refusing."""
    monkeypatch.setenv("HF_TOKEN", "test-token")
    d = _full_stub_args(tmp_path, upload=True, gguf=True, upload_cmd="true")
    assert gp.main(_argv(d)) == 44
    out = capsys.readouterr().out
    assert "release-evidence" in out and "no HF release without the promotion gate" in out
    assert not (tmp_path / "work" / "handoff").exists()  # nothing ran
    d = _full_stub_args(tmp_path, upload=True, gguf=True, upload_cmd="true", dryrun=True)
    assert gp.main(_argv(d)) == 0
    out = capsys.readouterr().out
    assert "would refuse this host" in out and "promote_flagship.py" not in out


@pytest.mark.parametrize("change, promoted", [({}, True), ({"coding_canary": 47}, False)])
def test_main_stops_a_held_candidate_at_the_promotion_gate(tmp_path, capsys, monkeypatch, change, promoted):
    """G43 end to end: the real gate step runs over the real receipt. A held
    candidate stops the chain with a failed promotion_gate receipt and
    promote_flagship is never reached; a promoted one carries on to it."""
    monkeypatch.setenv("HF_TOKEN", "test-token")
    monkeypatch.delenv("HF_TOKEN_FILE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "nohome"))
    _hf_cli_on_path(tmp_path, monkeypatch)
    _merged(tmp_path)
    d = _full_stub_args(tmp_path, run_dir=tmp_path / "run", gguf=False, mlx=True, mlx_cmd="true",
                        upload=True, upload_cmd="true", promote_flagship=True, **_release(tmp_path, **change))
    rc = gp.main(_argv(d))
    hand = tmp_path / "work" / "handoff"
    recs = {p.stem: json.loads(p.read_text()) for p in hand.glob("*.json")}
    assert recs["upload"]["ok"] is True
    assert recs["promotion_gate"]["ok"] is promoted
    assert ("promote_flagship" in recs) is promoted
    assert rc == 44
    log = (hand / "promotion_gate.log").read_text()
    assert ('"promoted": ' + ("true" if promoted else "false")) in log
    if not promoted:
        assert "REFUSED: coding_canary_below_floor" in log
    else:
        # the chain carried on to promote_flagship; the stub run has nothing to promote
        assert recs["promote_flagship"]["rc"] != 0 and "release_tag" not in recs
