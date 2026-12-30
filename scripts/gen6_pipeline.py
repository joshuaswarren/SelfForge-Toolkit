#!/usr/bin/env python3
"""Gen-6 stage-chain handoff: Stage-0 gate -> Stage-1 SFT -> Stage-2 RL ->
post-run quant (GGUF + optional MLX) -> endpoint evals -> HF upload.

One command, fail-closed, receipt-carrying, restart-safe. Every gate the
Gen-5 post-run learned the hard way is a PRE-launch check here, not a
mid-run surprise:

  * GPU, free VRAM, disk headroom AND the mount the work-root lives on
    are all verified BEFORE step one -- a run that would have died at
    upload time (missing HF auth) or at export time (no merged weights)
    refuses up front instead.
  * The work-root must not sit on the system root filesystem. Bulk
    artifacts belong on offload/big storage; a root-disk work dir is
    exactly how the CT got bloated. --allow-root-disk exists for dev.
  * merged/ is verified (config + weights + processor configs) and the
    tokenizer remote-code map repaired BEFORE the quant/eval legs, the
    same fixes postrun_vm.sh hot-patched on the VM.
  * Each completed step drops handoff/<step>.json; a re-run skips ok
    receipts (restart-safe) unless --force.
  * --dryrun prints the full plan + runs the preflight checks without
    launching anything (verdicts reported, never hidden).

Steps (default commands; --<step>-cmd overrides any exec step):

  preflight    GPU / disk+mount / HF auth / required tools / corpus shape
  stage0_gate  ttsp.py check-gate --wait-gate polls until it lands
  corpus_gate  sft_overfit_guard.py check-corpus --min-replay-frac
  stage1_sft   gen5_train.sh --backend cuda --ttsp-gate ... (or override)
  stage2_rl    gen6_rl_dryrun.py over the real corpus (harbor grader when
               --harbor-root is set); --stage2-cmd swaps in the trainer
  merged_check run dir has merged/ (or adapter/ -> merge_adapter.py);
               processor configs verified; tokenizer auto_map repaired
  gguf         export_gguf.sh (merge->f16->Q4_K_M + PLE int64 gate)
  mlx          optional MLX 4-bit leg (--mlx / --mlx-cmd)
  eval         serve merged (vllm) -> endpoint evals (--eval-cmd rows)
  upload       hf upload of artifacts + every handoff receipt
  promotion_gate  the G43 gate: scripts/release_tag.py plan over the candidate's
               receipt (Combined-157 above the incumbent, coding canary >= 48/50,
               zero prefix leaks, Fireworks promo) and the model-card lint; a
               held candidate stops the chain here, before anything is promoted
  promote_flagship  promote winning GGUF/MLX artifacts after upload
  release_tag  scripts/release_tag.py publish: the same gate again, then the
               model card is committed and tagged on the flagship repo

Usage:
    python3 gen6_pipeline.py --dryrun \
        --ttsp-gate gate.json --corpus /offload/gen6-corpus \
        --work-root /offload/gen6-run --model <gen6-base> \
        --hf-repo org/Gen6 --llama-bin /opt/llama.cpp/build/bin
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from promote_flagship import usd_arg, usd_text  # noqa: E402 - the G43 promo gate's USD parser
from selfforge.rsi import MODELS as RELEASE_MODELS, number_arg  # noqa: E402 - the G43 promotion gate

DEFAULT_FLAGSHIP_REPO = "joshuaswarren/SelfForge-35B"
REFUSE = 44

# ------------------------------------------------------------- preflight

PROC_CONFIGS = ("preprocessor_config.json",
                "video_preprocessor_config.json",
                "processor_config.json")


def _mounts(text: str | None = None) -> list[tuple[str, str]]:
    """(mountpoint, source) pairs, longest mountpoint first."""
    if text is None:
        text = Path("/proc/mounts").read_text()
    out = []
    for line in text.splitlines():
        f = line.split()
        if len(f) >= 2:
            out.append((f[1].replace("\\040", " "), f[0]))
    return sorted(out, key=lambda m: -len(m[0]))


def mountpoint_of(path: Path, mounts: list[tuple[str, str]]) -> str:
    p = str(path.resolve())
    best = "/"
    for mp, _src in mounts:
        if p == mp or p.startswith(mp.rstrip("/") + "/"):
            return mp
    return best


def check_gpu(need_mb: int, which=shutil.which, run=subprocess.run):
    if which("nvidia-smi") is None:
        return False, "nvidia-smi not found -- no GPU on this host"
    r = run(["nvidia-smi", "--query-gpu=memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        return False, f"nvidia-smi failed: {r.stderr.strip()[:200]}"
    vals = [int(x) for x in r.stdout.split() if x.isdigit()]
    if not vals:
        # unified-memory hosts (GB10/Spark) report [N/A] for memory.free —
        # the GPU exists; the floor cannot be verified, so warn not refuse.
        return True, ("GPU present; memory.free unqueryable "
                      "(unified memory) -- floor unverified")
    free = max(vals)
    if free < need_mb:
        return False, f"free VRAM {free} MiB < required {need_mb} MiB"
    return True, f"free VRAM {free} MiB >= {need_mb} MiB"


def check_disk(path: Path, need_gb: float, *,
               mounts: list[tuple[str, str]] | None = None,
               allow_root: bool = False):
    mounts = mounts if mounts is not None else _mounts()
    mp = mountpoint_of(path, mounts)
    if mp == "/" and not allow_root:
        return (False, f"work-root {path} resolves to the ROOT filesystem "
                       f"-- bulk artifacts go to offload storage "
                       f"(or pass --allow-root-disk for dev)")
    st = os.statvfs(path)
    free_gb = st.f_bavail * st.f_frsize / 1e9
    if free_gb < need_gb:
        return (False, f"free space on {mp}: {free_gb:.1f} GB "
                       f"< required {need_gb:.1f} GB")
    return True, f"{free_gb:.1f} GB free on {mp} >= {need_gb:.1f} GB"


def hf_token(env=os.environ, home: Path | None = None) -> str | None:
    if env.get("HF_TOKEN"):
        return env["HF_TOKEN"]
    if env.get("HF_TOKEN_FILE"):
        p = Path(env["HF_TOKEN_FILE"])
        if p.is_file():
            return p.read_text().strip()
    tok = (home or Path.home()) / ".cache/huggingface/token"
    return tok.read_text().strip() if tok.is_file() else None


def check_hf_auth(online: bool = False, token: str | None = None):
    token = token if token is not None else hf_token()
    if not token:
        return (False, "no HF token (HF_TOKEN / HF_TOKEN_FILE / "
                       "~/.cache/huggingface/token) -- checked BEFORE "
                       "training so the upload leg cannot strand the run")
    if not online:
        return True, "HF token present (offline check)"
    try:
        import urllib.request
        req = urllib.request.Request(
            "https://huggingface.co/api/whoami-v2",
            headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(req, timeout=20) as r:
            if r.status == 200:
                return True, "HF token valid (whoami-v2 200)"
    except Exception as e:
        return False, f"HF whoami failed: {e}"
    return False, "HF token rejected"


def check_tools(names: list[str], which=shutil.which):
    missing = [n for n in names if which(n) is None]
    if missing:
        return False, f"missing tools: {missing}"
    return True, f"tools present: {names}"


def check_corpus_shape(corpus: Path):
    need = ("train.jsonl", "rl_prompts.jsonl")
    missing = [f for f in need if not (corpus / f).is_file()]
    if missing:
        return False, f"corpus {corpus} missing {missing}"
    return True, f"corpus shards present: {need}"


def run_preflight(a) -> list[tuple[str, bool, str]]:
    """(check, ok, msg) rows -- dryrun reports all; a real run aborts on
    the first False."""
    checks = []
    if a.skip_gpu_check:
        checks.append(("gpu", True, "skipped (--skip-gpu-check)"))
    else:
        checks.append(("gpu", *check_gpu(a.gpu_need_mb)))
    a.work_root.mkdir(parents=True, exist_ok=True)
    checks.append(("disk", *check_disk(a.work_root, a.disk_need_gb,
                                       allow_root=a.allow_root_disk)))
    if a.upload:
        checks.append(("hf-auth",
                       *check_hf_auth(online=a.check_hf_online)))
    if promotes(a):
        checks.append(("release-evidence", *check_release_evidence(a)))
    tools = ["python3", "curl"]
    if a.upload:
        tools.append("hf")
    if a.gguf:
        tools += ["cmake"]  # llama-bin itself checked at the gguf step
    checks.append(("tools", *check_tools(tools)))
    checks.append(("corpus", *check_corpus_shape(a.corpus)))
    if a.ttsp_gate:
        try:
            gate_ok = a.wait_gate or a.ttsp_gate.is_file()
        except OSError:
            gate_ok = a.wait_gate
        checks.append(("ttsp-receipt-path", gate_ok, f"{a.ttsp_gate}"))
    for name, ok, msg in checks:
        print(f"[preflight] {'ok  ' if ok else 'FAIL'} {name}: {msg}")
    return checks


def promotes(a) -> bool:
    """Whether the chain is asked to release into the flagship repo."""
    return bool(a.upload and getattr(a, "promote_flagship", False) and (a.gguf or a.mlx))


RELEASE_FLAGS = ("release_receipt", "incumbent_score", "release_model", "release_tag")


def release_evidence_missing(a) -> list[str]:
    """The promotion gate's inputs the chain was not given."""
    return ["--" + name.replace("_", "-") for name in RELEASE_FLAGS if not getattr(a, name, None)]


def can_release(a) -> bool:
    """``promotes`` with the gate's evidence in hand: the plan's release steps."""
    return promotes(a) and not release_evidence_missing(a)


def check_release_evidence(a) -> tuple[bool, str]:
    """The promotion gate's inputs, or a refusal: no HF release without them.

    promote_flagship is the release, so the candidate's receipt, the
    incumbent's score, the model family and the release tag are required
    together whenever the chain would promote; omitting one is how a gate
    gets bypassed.
    """
    missing = release_evidence_missing(a)
    if missing:
        return False, (f"promote_flagship needs {', '.join(missing)}: "
                       f"no HF release without the promotion gate "
                       f"(or pass --no-promote-flagship)")
    return True, (f"{a.release_receipt} (SelfForge-{a.release_model} vs incumbent "
                  f"{usd_text(a.incumbent_score)}, tag {a.release_tag})")


def release_command(a, command: str) -> str:
    """``release_tag.py <command>`` over the candidate, every argument quoted."""
    flagship_repo = getattr(a, "flagship_repo", DEFAULT_FLAGSHIP_REPO)
    cmd = (f"python3 {HERE}/release_tag.py {command} "
           f"--model {shlex.quote(str(a.release_model))} "
           f"--receipt {shlex.quote(str(a.release_receipt))} "
           f"--incumbent-score {shlex.quote(usd_text(a.incumbent_score))} "
           f"--repo {shlex.quote(str(flagship_repo))} "
           f"--tag {shlex.quote(str(a.release_tag))}")
    paid_fallback = getattr(a, "paid_fallback_usd", None)
    if paid_fallback is not None:
        cmd += f" --paid-fallback-usd {usd_text(paid_fallback)}"
    return cmd


# ---------------------------------------------------------- merged check

def verify_merged(merged: Path) -> list[str]:
    """Problems with a merged-weights dir; empty list = servable."""
    probs = []
    if not merged.is_dir():
        return [f"no merged/ dir at {merged} -- fail-closed: a run that "
                f"never merged its adapter cannot reach export"]
    if not (merged / "config.json").is_file():
        probs.append("merged/config.json missing")
    if not list(merged.glob("*.safetensors")):
        probs.append("merged/ has no *.safetensors weights")
    for f in PROC_CONFIGS:
        if not (merged / f).is_file():
            probs.append(f"merged/{f} missing (processor configs must "
                         f"be carried into the merge -- vllm dies "
                         f"minutes in without them)")
    if not (merged / "tokenizer_config.json").is_file():
        probs.append("merged/tokenizer_config.json missing")
    return probs


def repair_tokenizer(merged: Path, tokenizer_class: str = "Qwen4Tokenizer",
                     auto_map_module: str = "tokenization_qwen4.Qwen4Tokenizer"):
    """save_pretrained rewrites tokenizer_config.json with a backends
    entry and drops the remote-code tokenizer class; vllm's chat renderer
    then 400s on /v1/chat/completions. Restore class + auto_map.
    Idempotent. Returns True when the file was changed."""
    p = merged / "tokenizer_config.json"
    c = json.loads(p.read_text())
    changed = False
    if c.get("tokenizer_class") != tokenizer_class:
        c["tokenizer_class"] = tokenizer_class
        changed = True
    am = c.setdefault("auto_map", {})
    if am.get("AutoTokenizer") != [auto_map_module, None]:
        am["AutoTokenizer"] = [auto_map_module, None]
        changed = True
    if changed:
        p.write_text(json.dumps(c, indent=2) + "\n")
    return changed


# -------------------------------------------------------------- the plan

def _fmt(template: str, ctx: dict) -> str:
    return template.format(**{k: shlex.quote(str(v)) for k, v in ctx.items()})


def build_plan(a) -> list[dict]:
    """Ordered steps. kind=gate: run cmd, rc!=0 aborts. kind=check: python
    predicate over the run dir. kind=exec: run cmd, rc!=0 aborts."""
    ctx = {
        "here": HERE, "gate": a.ttsp_gate, "corpus": a.corpus,
        "work": a.work_root, "model": a.model, "repo": a.hf_repo,
        "run": a.run_dir or (a.work_root / "stage1"),
        "frac": a.min_replay_frac, "llama_bin": a.llama_bin,
        "harbor_root": a.harbor_root, "port": a.serve_port,
    }
    steps = []

    gate_cmd = f"python3 {HERE}/ttsp.py check-gate {shlex.quote(str(a.ttsp_gate))}"
    steps.append({"name": "stage0_gate", "kind": "gate", "cmd": gate_cmd})

    steps.append({"name": "corpus_gate", "kind": "gate",
                  "cmd": f"python3 {HERE}/sft_overfit_guard.py check-corpus "
                         f"{shlex.quote(str(a.corpus))} --min-replay-frac "
                         f"{a.min_replay_frac}"})

    s1 = a.stage1_cmd or (
        f"{HERE}/gen5_train.sh --backend cuda --model {ctx['model']} "
        f"--corpus {ctx['corpus']} --out {ctx['work']}/stage1 "
        f"--ttsp-gate {ctx['gate']} --min-replay-frac {a.min_replay_frac}")
    steps.append({"name": "stage1_sft", "kind": "exec", "cmd": s1})

    s2 = a.stage2_cmd
    if not s2:
        s2 = (f"python3 {HERE}/gen6_rl_dryrun.py --prompts "
              f"{ctx['corpus']}/rl_prompts.jsonl --ttsp-gate {ctx['gate']}")
        if a.harbor_root:
            s2 += f" --grader harbor --harbor-root {ctx['harbor_root']}"
        if a.stage2_lt2:
            s2 += " --lt2"
        if a.stage2_maple:
            s2 += " --maple"
        if a.stage2_crossdlm:
            s2 += " --crossdlm"
    steps.append({"name": "stage2_rl", "kind": "exec", "cmd": s2})

    steps.append({"name": "merged_check", "kind": "check",
                  "run_dir": ctx["run"]})

    if a.gguf:
        steps.append({"name": "gguf", "kind": "exec",
                      "cmd": f"BASE={ctx['run']}/merged bash "
                             f"{HERE}/export_gguf.sh {ctx['run']} "
                             f"{ctx['llama_bin']}"})
    if a.mlx:
        steps.append({"name": "mlx", "kind": "exec",
                      "cmd": a.mlx_cmd or
                             f"mlx_lm.convert --hf-path {ctx['run']}/merged "
                             f"--mlx-path {ctx['run']}/mlx-4bit -q"})
    if a.eval_cmds:
        for i, cmd in enumerate(a.eval_cmds):
            steps.append({"name": f"eval_{i}", "kind": "exec",
                          "cmd": _fmt(cmd, ctx)})
    if a.upload:
        steps.append({"name": "upload", "kind": "exec",
                      "cmd": a.upload_cmd or
                             f"hf upload {ctx['repo']} {ctx['work']}/handoff "
                             f"postrun/handoff"})
        flagship_repo = getattr(a, "flagship_repo", DEFAULT_FLAGSHIP_REPO)
        if can_release(a):
            # G43: the promotion gate runs before the flagship repo is touched,
            # and the release tag re-runs it before the card and tag go up.
            steps.append({"name": "promotion_gate", "kind": "gate",
                          "cmd": release_command(a, "plan")})
            promo = (f"python3 {HERE}/promote_flagship.py "
                     f"--flagship-repo {shlex.quote(str(flagship_repo))}")
            # G43: the gate refuses a release after the Fireworks free-training
            # promo ends unless the paid fallback is declared at $0.
            paid_fallback = getattr(a, "paid_fallback_usd", None)
            if paid_fallback is not None:
                promo += f" --paid-fallback-usd {usd_text(paid_fallback)}"
            run_name = Path(ctx["run"]).name
            if a.gguf:
                promo += (f" --local-file "
                          f"{shlex.quote(str(ctx['run']))}/{shlex.quote(run_name)}-Q4_K_M.gguf")
            if a.mlx:
                promo += (f" --local-mlx-dir {shlex.quote(str(ctx['run']))}/mlx-4bit "
                          f"--mlx-subdir {shlex.quote(run_name)}-MLX-4bit")
            steps.append({"name": "promote_flagship", "kind": "exec",
                          "cmd": promo})
            steps.append({"name": "release_tag", "kind": "exec",
                          "cmd": release_command(a, "publish")})
    return steps


def run_cmd(cmd: str, log: Path, timeout: int | None) -> int:
    """Append stdout+stderr to the step log; return the rc."""
    with log.open("a") as lf:
        lf.write(f"\n$ {cmd}\n")
        lf.flush()
        p = subprocess.Popen(["bash", "-o", "pipefail", "-c", cmd],
                             stdout=lf, stderr=subprocess.STDOUT,
                             start_new_session=True)
        try:
            return p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            import signal
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            return 124


# --------------------------------------------------------------- runner

def _receipt_path(handoff: Path, name: str) -> Path:
    return handoff / f"{name}.json"


def _write_receipt(handoff: Path, name: str, ok: bool, **kw):
    handoff.mkdir(parents=True, exist_ok=True)
    rec = {"step": name, "ok": ok, "ts": time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **kw}
    _receipt_path(handoff, name).write_text(json.dumps(rec, indent=1))
    return rec


def wait_for_gate(path: Path, interval: int, timeout: int) -> bool:
    """Poll until the Stage-0 receipt exists (w7Z may still be running)."""
    deadline = time.time() + timeout
    while True:
        try:
            if path.is_file():
                return True
        except OSError:
            pass
        if time.time() > deadline:
            return False
        print(f"[gate] waiting for {path} ...")
        time.sleep(interval)


def _run_merged_check(run_dir: Path, log: Path) -> tuple[bool, list[str]]:
    """merged/ verified or built; processor configs + tokenizer repair."""
    merged = run_dir / "merged"
    if not merged.is_dir() and (run_dir / "adapter").is_dir():
        r = run_cmd(f"python3 {HERE}/merge_adapter.py "
                    f"--adapter {shlex.quote(str(run_dir / 'adapter'))} "
                    f"--out {shlex.quote(str(merged))}", log, None)
        if r != 0:
            return False, [f"merge_adapter rc={r}"]
    probs = verify_merged(merged)
    if probs:
        return False, probs
    if repair_tokenizer(merged):
        with log.open("a") as lf:
            lf.write("[merged] tokenizer auto_map repaired for "
                     "remote-code class\n")
    return True, []


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ttsp-gate", type=Path, required=True)
    ap.add_argument("--wait-gate", action="store_true",
                    help="poll for the Stage-0 receipt instead of "
                         "failing when absent")
    ap.add_argument("--gate-poll-sec", type=int, default=300)
    ap.add_argument("--gate-timeout-sec", type=int, default=6 * 3600)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--work-root", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path,
                    help="run dir carrying adapter/merged (default "
                         "<work-root>/stage1)")
    ap.add_argument("--model", required=True, help="Gen-6 base for stage-1")
    ap.add_argument("--hf-repo", default="",
                    help="upload target repo (required when --upload)")
    ap.add_argument("--min-replay-frac", type=float, default=0.30)
    ap.add_argument("--harbor-root", type=Path,
                    help="task-bundle root -> stage2 grades via "
                         "--grader harbor")
    # preflight tuning
    ap.add_argument("--gpu-need-mb", type=int, default=110000,
                    help="free VRAM (MiB) needed before launch")
    ap.add_argument("--disk-need-gb", type=float, default=120.0)
    ap.add_argument("--allow-root-disk", action="store_true")
    ap.add_argument("--skip-gpu-check", action="store_true")
    ap.add_argument("--check-hf-online", action="store_true")
    # leg switches
    ap.add_argument("--skip-stage1", action="store_true",
                    help="run dir already trained (postrun-only chain)")
    ap.add_argument("--gguf", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--llama-bin", type=Path,
                    default=Path("/root/llama.cpp/build/bin"))
    ap.add_argument("--mlx", action="store_true")
    ap.add_argument("--mlx-cmd", default="")
    ap.add_argument("--eval-cmd", dest="eval_cmds", action="append",
                    default=[],
                    help="endpoint eval command; {run} {port} {work} "
                         "fields expand (repeatable)")
    ap.add_argument("--serve-port", type=int, default=8100)
    ap.add_argument("--upload", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--upload-cmd", default="")
    ap.add_argument("--flagship-repo", default=DEFAULT_FLAGSHIP_REPO,
                    help="flagship HF repo for winning GGUF/LoRA/MLX artifacts "
                         f"(default: {DEFAULT_FLAGSHIP_REPO})")
    ap.add_argument("--promote-flagship", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="promote winning GGUF/MLX artifacts into --flagship-repo "
                         "after eval + upload")
    ap.add_argument("--paid-fallback-usd", type=usd_arg, default=None,
                    metavar="USD",
                    help="cost of the release's paid fallback once the Fireworks "
                         "free-training promo ends; passed to the promotion gate, "
                         "promote_flagship.py and release_tag.py, which refuse a "
                         "release after that date unless it is 0")
    # G43 promotion gate: required together whenever the chain would promote
    ap.add_argument("--release-receipt", type=Path, default=None,
                    help="candidate receipt for the promotion gate: JSON with model, "
                         "candidate_score (Combined-157), coding_canary, prefix_leaks")
    ap.add_argument("--incumbent-score", type=number_arg, default=None, metavar="N",
                    help="pinned generation's Combined-157 score the candidate must beat")
    ap.add_argument("--release-model", choices=RELEASE_MODELS, default=None,
                    help="candidate model family the receipt must name")
    ap.add_argument("--release-tag", default=None, metavar="NAME",
                    help="release tag release_tag.py creates on --flagship-repo")
    # step overrides
    ap.add_argument("--stage1-cmd", default="")
    ap.add_argument("--stage2-cmd", default="")
    ap.add_argument("--stage2-lt2", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="default stage2: LT2 looped student rollout "
                         "logits (--stage2-cmd ignores these)")
    ap.add_argument("--stage2-maple",
                    action=argparse.BooleanOptionalAction, default=True,
                    help="default stage2: MAPLE+Uni-LaDiR reveal-order "
                         "ELBO leg")
    ap.add_argument("--stage2-crossdlm",
                    action=argparse.BooleanOptionalAction, default=True,
                    help="default stage2: CrossDLM drafter leg")
    ap.add_argument("--step-timeout", type=int, default=48 * 3600)
    ap.add_argument("--force", action="store_true",
                    help="re-run steps with ok receipts")
    ap.add_argument("--dryrun", action="store_true",
                    help="print plan + run preflight checks only")
    a = ap.parse_args(argv)

    if a.upload and not (a.hf_repo or a.upload_cmd):
        ap.error("--upload needs --hf-repo or --upload-cmd")

    # ---------------- preflight (always real checks) ----------------
    checks = run_preflight(a)
    bad = [m for n, ok, m in checks if not ok]
    if a.dryrun:
        print("\n[dryrun] plan:")
        for s in build_plan(a):
            detail = s.get("cmd") or f"<check: {s.get('run_dir')}>"
            print(f"  {s['name']:>12} [{s['kind']}] {detail}")
        if bad:
            print(f"\n[dryrun] {len(bad)} preflight check(s) would "
                  f"refuse this host")
        return 0
    if bad:
        print(f"[pipeline] REFUSE: preflight failed: {bad[0]}",
              file=sys.stderr)
        return REFUSE

    handoff = a.work_root / "handoff"
    handoff.mkdir(parents=True, exist_ok=True)
    if a.wait_gate:
        if not wait_for_gate(a.ttsp_gate, a.gate_poll_sec,
                             a.gate_timeout_sec):
            print(f"[pipeline] FAIL: {a.ttsp_gate} never landed",
                  file=sys.stderr)
            _write_receipt(handoff, "stage0_gate", False,
                           reason="gate wait timed out")
            return REFUSE
        a.ttsp_gate = a.ttsp_gate.resolve()

    plan = build_plan(a)
    for s in plan:
        if a.skip_stage1 and s["name"] == "stage1_sft":
            _write_receipt(handoff, s["name"], True, skipped=True,
                           reason="--skip-stage1")
            continue
        rp = _receipt_path(handoff, s["name"])
        if rp.is_file() and not a.force:
            rec = json.loads(rp.read_text())
            if rec.get("ok"):
                print(f"[step] {s['name']}: ok receipt exists -- skip")
                continue
        print(f"[step] {s['name']} ...")
        if s["kind"] == "check":
            ok, probs = _run_merged_check(Path(s["run_dir"]),
                                          handoff / "merged_check.log")
            _write_receipt(handoff, s["name"], ok, problems=probs)
            if not ok:
                print(f"[pipeline] FAIL merged_check: {probs}",
                      file=sys.stderr)
                return REFUSE
            continue
        rc = run_cmd(s["cmd"], handoff / f"{s['name']}.log",
                     a.step_timeout)
        _write_receipt(handoff, s["name"], rc == 0, rc=rc, cmd=s["cmd"])
        if rc != 0:
            print(f"[pipeline] FAIL {s['name']}: rc={rc} "
                  f"(see {handoff}/{s['name']}.log)", file=sys.stderr)
            return REFUSE
    print(f"[pipeline] DONE: all receipts in {handoff}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
