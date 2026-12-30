"""Tests for scripts/sft_overfit_guard.py — the Gen-6 replay-mix floor,
the OptBench banned-op corpus scan, and the token-accuracy early-stop
predicate. All fixtures are synthetic; no torch, no GPU."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import sft_overfit_guard as og
import prepare_corpus as pc


def _row(answer="x = 1 + 1", replay=False, source=None):
    r = {"messages": [{"role": "user", "content": "solve"},
                      {"role": "assistant", "content": answer}]}
    if replay:
        r["replay"] = True
    if source:
        r["source"] = source
    return r


def _corpus(tmp_path, rows, report=None):
    d = tmp_path / "corpus"
    d.mkdir()
    (d / "train.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows))
    if report is not None:
        (d / "report.json").write_text(json.dumps(report))
    return d


# --- banned_source: the OptBench-v4 delegation contract -------------------

def test_banned_torch_calls():
    for src in ("z = torch.matmul(x, y)",
                "z = torch.cat([a, b])",
                "v, i = torch.topk(x, 3)",
                "z = torch.einsum('ij,jk->ik', a, b)"):
        assert og.banned_source(src) is not None, src


def test_banned_matmul_operator_and_methods():
    assert og.banned_source("z = a @ b") is not None
    assert og.banned_source("z = a.matmul(b)") is not None
    assert og.banned_source("v, i = x.topk(2)") is not None


def test_banned_alias_and_module():
    assert og.banned_source("import torch as t\nz = t.matmul(a, b)") is not None
    assert og.banned_source("import numpy as np\nz = np.dot(a, b)") is not None


def test_benign_source_passes():
    assert og.banned_source(
        "def forward(x):\n    acc = 0\n    for i in range(x.shape[0]):\n"
        "        acc += x[i] * x[i]\n    return acc") is None
    assert og.banned_source("here is how the kernel works, in words") is None


def test_fenced_blocks_scanned():
    prose = 'explanation\n```python\nz = torch.matmul(a, b)\n```\nmore text'
    hits = [og.banned_source(b) for b in og.code_blocks(prose)]
    assert any(h is not None for h in hits)


# --- check-corpus ----------------------------------------------------------

def test_legacy_corpus_warns_but_passes(tmp_path):
    d = _corpus(tmp_path, [_row() for _ in range(10)])
    v = og.check_corpus(d, min_replay_frac=0.10, max_banned_frac=0.05,
                        strict=False)
    assert v["ok"] and v["replay_floor"] is None


def test_strict_refuses_unmarked_corpus(tmp_path):
    d = _corpus(tmp_path, [_row() for _ in range(10)])
    v = og.check_corpus(d, min_replay_frac=0.10, max_banned_frac=0.05,
                        strict=True)
    assert not v["ok"] and not v["replay_ok"]


def test_declared_zero_replay_refuses(tmp_path):
    d = _corpus(tmp_path, [_row() for _ in range(10)],
                report={"replay_frac": 0.0})
    v = og.check_corpus(d, min_replay_frac=0.10, max_banned_frac=0.05,
                        strict=False)
    assert not v["ok"] and not v["replay_ok"]


def test_replay_floor_met_passes(tmp_path):
    rows = [_row() for _ in range(8)] + [_row(replay=True) for _ in range(2)]
    d = _corpus(tmp_path, rows)
    v = og.check_corpus(d, min_replay_frac=0.10, max_banned_frac=0.05,
                        strict=False)
    assert v["ok"] and v["replay_frac"] == 0.2


def test_banned_frac_over_ceiling_refuses(tmp_path):
    rows = [_row("z = torch.matmul(a, b)", replay=(i < 2))
            for i in range(10)]
    d = _corpus(tmp_path, rows)
    v = og.check_corpus(d, min_replay_frac=0.10, max_banned_frac=0.05,
                        strict=False)
    assert not v["ok"] and not v["banned_ok"] and v["banned_rows"] == 10
    assert any("matmul" in h for _, h in v["banned_hits"])


def test_check_corpus_accepts_single_file(tmp_path):
    f = tmp_path / "rows.jsonl"
    f.write_text(json.dumps(_row(replay=True)) + "\n" +
                 json.dumps(_row()) + "\n")
    v = og.check_corpus(f, min_replay_frac=0.10, max_banned_frac=0.05,
                        strict=False)
    assert v["ok"] and v["replay_frac"] == 0.5


def test_cli_refuses_with_44(tmp_path, capsys):
    d = _corpus(tmp_path, [_row() for _ in range(5)],
                report={"replay_frac": 0.0})
    rc = og.main(["check-corpus", str(d)])
    assert rc == 44
    assert "REFUSING" in capsys.readouterr().err


# --- token-accuracy early-stop predicate ----------------------------------

def test_acc_saturated():
    hist = [{"mean_token_accuracy": a}
            for a in (0.80, 0.96, 0.97, 0.98)]
    fired, last = og.acc_saturated(hist, cap=0.95, window=3)
    assert fired and last == 0.98
    fired, _ = og.acc_saturated(hist[:1], cap=0.95, window=3)
    assert not fired
    hist2 = hist + [{"mean_token_accuracy": 0.90}]
    fired, _ = og.acc_saturated(hist2, cap=0.95, window=3)
    assert not fired


def test_acc_value_key_fallbacks():
    assert og.acc_value({"mean_token_accuracy": 0.9}) == 0.9
    assert og.acc_value({"token_acc": 0.8}) == 0.8
    assert og.acc_value({"loss": 0.5}) is None


def test_watch_once_fires_and_writes_stop_file(tmp_path):
    state = tmp_path / "ckpt" / "trainer_state.json"
    state.parent.mkdir()
    state.write_text(json.dumps({"log_history": [
        {"mean_token_accuracy": 0.96},
        {"mean_token_accuracy": 0.97},
        {"mean_token_accuracy": 0.98}]}))
    stop = tmp_path / "EARLY-STOP"
    rc = og.main(["watch", str(tmp_path / "ckpt"), "--once",
                  "--acc-cap", "0.95", "--window", "3",
                  "--stop-file", str(stop)])
    assert rc == 0 and stop.is_file()


def test_watch_once_not_saturated(tmp_path):
    state = tmp_path / "trainer_state.json"
    state.write_text(json.dumps({"log_history": [
        {"mean_token_accuracy": 0.90}]}))
    rc = og.main(["watch", str(state), "--once", "--window", "3"])
    assert rc == 2


# --- prepare_corpus carries the replay marker ------------------------------

def test_prepare_corpus_tags_and_reports_replay(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    rows = [_row() for _ in range(18)] + [_row(replay=True) for _ in range(2)]
    (src / "rows.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "out"
    sys.argv = ["prepare_corpus.py", "--corpus", str(src), "--out", str(out),
                "--valid-frac", "0.1", "--seed", "1"]
    pc.main()
    report = json.loads((out / "report.json").read_text())
    assert report["replay_rows"] == 2 and abs(report["replay_frac"] - 0.1) < 1e-9
    emitted = [json.loads(line) for line in
               (out / "train.jsonl").read_text().splitlines() if line.strip()]
    tagged = [r for r in emitted if r.get("replay") is True]
    assert len(tagged) >= 1 and all("messages" in r for r in tagged)
