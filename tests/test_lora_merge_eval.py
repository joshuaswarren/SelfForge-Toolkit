"""Offline, real safetensors round trips, with independent delta-space oracles."""

import json
import math
from hashlib import sha256

import pytest
import torch
from safetensors.torch import load_file, save_file

from scripts import adapter_soup_lab as soup
from scripts import gen83_compare_and_promote as gate
from scripts import lora_merge_eval as cli

Q, V = (f"base_model.model.layers.0.self_attn.{key}_proj" for key in "qv")
WEIGHTS, CONFIG = "adapter_model.safetensors", "adapter_config.json"


def _parent(path, rank, alpha, seed):
    path.mkdir()
    gen = torch.Generator().manual_seed(seed)
    state = {}
    for name in (V, Q):
        state[name + ".lora_A.weight"] = torch.randn(rank, 5, generator=gen)
        state[name + ".lora_B.weight"] = torch.randn(4, rank, generator=gen)
    save_file(state, path / WEIGHTS)
    config = {"base_model_name_or_path": "tiny", "revision": "v1", "peft_type": "LORA",
              "target_modules": ["q_proj", "v_proj"], "r": rank, "lora_alpha": alpha}
    (path / CONFIG).write_text(json.dumps(config))
    return path


@pytest.fixture
def parents(tmp_path):
    return [_parent(tmp_path / f"p{i}", r, a, i) for i, (r, a) in enumerate([(2, 3), (1, 4), (3, 2)])]


def _args(parents, out, *flags):
    return ["build", "--sft", str(parents[0]), *[x for p in parents[1:] for x in ("--rl", str(p))],
            "--out-dir", str(out), *flags]


def _deltas(path):
    state, cfg = soup.load_adapter_dir(path)
    assert cfg["r"] == soup.lora_parent_rank(state)
    return soup.lora_to_effective_deltas(state, lora_alpha=cfg["lora_alpha"])[0]


def _hashes(path):
    return {key: sha256((path / file).read_bytes()).hexdigest()
            for key, file in [("artifact_sha256", WEIGHTS), ("config_sha256", CONFIG)]}


def test_build_all_parents_in_delta_space(parents, tmp_path, capsys):
    out = tmp_path / "grid"
    before = list(map(_hashes, parents))
    assert cli.main(_args(parents, out, "--rank", "4", "--sft-weight", "0.5", "--seed", "9",
                          "--density", "0.7", "--drop-rate", "0.25", "--rank-budget", "5")) == 0
    assert json.loads(capsys.readouterr().out)["manifest"] == str(out / "merge.json")
    assert before == list(map(_hashes, parents))
    report = json.loads((out / "merge.json").read_text())
    assert report["weights"] == [0.5, 0.25, 0.25]
    assert report["seed"] == 9
    a, b, c = map(_deltas, parents)
    dare, _ = soup.merge_dare_ties([a, b, c], [0.5, 0.25, 0.25], density=0.7, drop_rate=0.25, seed=9)
    ab, _ = soup.merge_slerp(a, b, t=1 / 3)
    slerp, _ = soup.merge_slerp(ab, c, t=0.25)
    for method, expected in [("dare_ties", dare), ("slerp", slerp)]:
        entry = report["candidates"][method]
        assert entry["rank_allocation"]["budget"] == 5
        assert entry["rank_allocation"]["uniform_retained"] == pytest.approx(1)
        assert entry["rank_allocation"]["modules"].keys() == {Q, V}
        assert entry["evidence"] == _hashes(out / method)
        assert json.loads((out / method / CONFIG).read_text())["r"] == 4
        torch.testing.assert_close(_deltas(out / method), expected, rtol=1e-5, atol=1e-6)


def _build(parents, out, *flags):
    assert cli.main(_args(parents, out, *flags)) == 0
    return json.loads((out / "merge.json").read_text())


def test_truncation_uses_spectrum_before_refactor(parents, tmp_path):
    out = tmp_path / "grid"
    report = _build(parents, out, "--rank", "1")
    for method, entry in report["candidates"].items():
        diag = entry["rank_allocation"]
        assert 0 < diag["uniform_retained"] < 1
        actual = sum(float(w.square().sum()) for w in _deltas(out / method).values())
        assert actual == pytest.approx(diag["uniform_retained"] * sum(m["energy"] for m in diag["modules"].values()))


def test_seed_repeats_and_only_changes_dare(parents, tmp_path):
    for i, seed in enumerate((1, 1, 2)):
        _build(parents, tmp_path / str(i), "--seed", str(seed))
    for method in ("dare_ties", "slerp"):
        a, b, c = [_deltas(tmp_path / str(i) / method) for i in range(3)]
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        assert torch.allclose(a[Q], c[Q]) == (method == "slerp")


def test_slerp_respects_rl_checkpoint_order(parents, tmp_path):
    forward, reverse = tmp_path / "forward", tmp_path / "reverse"
    _build(parents, forward)
    _build([parents[0], parents[2], parents[1]], reverse)
    assert not torch.allclose(_deltas(forward / "slerp")[Q], _deltas(reverse / "slerp")[Q])


def test_zero_and_antiparallel_fallback_with_padding(parents, tmp_path):
    for i, path in enumerate(parents[:2]):
        delta = torch.zeros(4, 5)
        delta[0, 0] = (1, -3)[i]
        save_file({f"{name}.lora_{side}.weight": tensor for name, w in [(Q, delta), (V, torch.zeros_like(delta))]
                   for side, tensor in [("A", w), ("B", torch.eye(4))]}, path / WEIGHTS)
        cfg = json.loads((path / CONFIG).read_text())
        (path / CONFIG).write_text(json.dumps(dict(cfg, r=4, lora_alpha=4)))
    out = tmp_path / "grid"
    _build(parents[:2], out, "--rank", "6", "--sft-weight", "0.25")
    result = _deltas(out / "slerp")
    assert result[Q][0, 0].item() == pytest.approx(-2)
    assert not result[V].any()
    assert soup.lora_parent_rank(load_file(out / "slerp" / WEIGHTS)) == 6


@pytest.mark.parametrize("weight", ["0", "1"])
def test_two_parent_slerp_endpoints(parents, tmp_path, weight):
    out = tmp_path / "grid"
    _build(parents[:2], out, "--sft-weight", weight)
    torch.testing.assert_close(_deltas(out / "slerp"), _deltas(parents[1 - int(weight)]), rtol=1e-5, atol=1e-6)


def _reject(parents, out, *flags):
    assert cli.main(_args(parents, out, *flags)) == 2
    assert not (out / "merge.json").exists() and not (out / "dare_ties").exists()


@pytest.mark.parametrize("flag, value", [("--rank", "0"), ("--rank-budget", "1"), ("--seed", "-1"),
                                          ("--density", "0.29"), ("--density", "nan"), ("--drop-rate", "1"),
                                          ("--drop-rate", "-0.1"), ("--sft-weight", "inf"), ("--sft-weight", "-1")])
def test_bad_recipe(parents, tmp_path, flag, value):
    _reject(parents, tmp_path / "grid", flag, value)


@pytest.mark.parametrize("change", [{"r": 4}, {"r": True}, {"lora_alpha": 0}, {"lora_alpha": math.inf},
                                    {"lora_alpha": "2"}, {"lora_alpha": True},
                                    {"use_dora": True}, {"use_rslora": True}, {"bias": "all"},
                                    {"rank_pattern": {"q_proj": 1}}, {"base_model_name_or_path": "other"},
                                    {"revision": "v2"}, {"peft_type": "IA3"}])
def test_reject_incompatible_extra_config(parents, tmp_path, change):
    cfg = parents[-1] / CONFIG
    cfg.write_text(json.dumps({**json.loads(cfg.read_text()), **change}))
    _reject(parents, tmp_path / "grid")


@pytest.mark.parametrize("fault", ["orphan", "module", "rank", "shape", "nan", "integer", "empty", "scalar", "badfile"])
def test_invalid_weights_never_publish_partial_grid(parents, tmp_path, fault):
    path = parents[-1] / WEIGHTS
    sd = load_file(path)
    key = V + ".lora_B.weight"
    if fault == "orphan":
        del sd[key]
    elif fault == "module":
        sd = {k: v for k, v in sd.items() if k.startswith(Q)}
    elif fault == "badfile":
        path.write_bytes(b"bad safetensors")
    else:
        sd[key] = {"rank": torch.ones(4, 1), "shape": torch.ones(3, 3), "nan": torch.full((4, 3), float("nan")),
                   "integer": sd[key].int(), "empty": torch.empty(0, 3), "scalar": torch.tensor(1.)}[fault]
    if fault != "badfile":
        save_file(sd, path)
    _reject(parents, tmp_path / "grid")


def test_duplicate_parent_or_nonempty_output(parents, tmp_path):
    out = tmp_path / "grid"
    _reject(parents + [parents[0]], out)
    out.mkdir(exist_ok=True)
    (out / "keep").write_text("untouched")
    _reject(parents, out)
    assert (out / "keep").read_text() == "untouched"


def _evaluation(root, adapter, passes):
    root.mkdir()
    summary = {}
    for suite in gate.PAIRED:
        ids = sorted(gate.EXPECTED[suite])
        rows = [dict(task_id=task, passed=i < passes, verdict="pass" if i < passes else "fail",
                     speedup=2.0 if i < passes else None) for i, task in enumerate(ids)]
        (root / f"{suite}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        summary[suite] = dict(passed=passes, total=len(ids), geomean_speedup=2.0)
    (root / "summary.json").write_text(json.dumps(summary))
    path = root / "eval.json"
    path.write_text(json.dumps(dict(family="tiny", eval_summary="summary.json", **_hashes(adapter))))
    return str(path)


def test_score_paired_recorded_results_and_negative_control(tmp_path, parents, capsys):
    out = tmp_path / "grid"
    _build(parents, out)
    capsys.readouterr()
    baseline = _evaluation(tmp_path / "base", parents[0], 20)
    dare = _evaluation(tmp_path / "a", out / "dare_ties", 21)
    slerp = _evaluation(tmp_path / "b", out / "slerp", 19)
    args = ["score", "--grid-dir", str(out), "--baseline", baseline,
            "--candidate", f"dare_ties={dare}", "--candidate", f"slerp={slerp}"]
    assert cli.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["baseline"]["scores"][gate.V5H]["total"] == 42
    for method, delta in [("dare_ties", 1), ("slerp", -1)]:
        candidate = report["candidates"][method]
        assert candidate["scores"][gate.V4]["total"] == 60
        assert candidate["rank_allocation"]["used"] > 0
        for suite in gate.PAIRED:
            assert candidate["comparison"][suite]["delta_passes"] == delta

    assert cli.main([*args[:-1], f"slerp={dare}"]) == 2
    assert cli.main([*args, "--candidate", f"slerp={slerp}"]) == 2
    assert cli.main([*args[:-1], f"unknown={slerp}"]) == 2
    assert cli.main([*args[:4], slerp, *args[5:]]) == 2
    run = json.loads((tmp_path / "a/eval.json").read_text())
    (tmp_path / "a/eval.json").write_text(json.dumps(dict(run, config_sha256="a" * 64)))
    assert cli.main(args) == 2
    assert "config_sha256 does not match" in capsys.readouterr().err
    (tmp_path / "a/eval.json").write_text(json.dumps(run))
    rows = tmp_path / "b/optbench_v5h.jsonl"
    rows.write_text("\n".join(rows.read_text().splitlines()[:-1]))
    assert cli.main(args) == 2
    assert "incomplete task coverage" in capsys.readouterr().err


@pytest.mark.parametrize("file", [WEIGHTS, CONFIG])
def test_score_rejects_changed_adapter(tmp_path, parents, file):
    out = tmp_path / "grid"
    _build(parents, out)
    baseline = _evaluation(tmp_path / "base", parents[0], 20)
    candidate = _evaluation(tmp_path / "run", out / "slerp", 23)
    with (out / "slerp" / file).open("ab") as f:
        f.write(b" ")
    assert cli.main(["score", "--grid-dir", str(out), "--baseline", baseline,
                     "--candidate", f"slerp={candidate}"]) == 2


@pytest.mark.parametrize("contents", [{}, {"schema": "lora-merge/1", "parents": []}])
def test_bad_manifest_fails_cleanly(tmp_path, contents, capsys):
    (tmp_path / "merge.json").write_text(json.dumps(contents))
    assert cli.main(["score", "--grid-dir", str(tmp_path), "--baseline", "sft.json",
                     "--candidate", "slerp=trial.json"]) == 2
    captured = capsys.readouterr()
    assert "manifest" in captured.err and not captured.out
