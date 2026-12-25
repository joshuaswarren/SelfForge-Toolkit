"""Tests for scripts/rco_rung_gate.py (Workbook #183).

JSON tensor maps stand in for real GGUFs so the gate logic is testable
without gguf-py or llama.cpp. Run: python3 -m pytest tests/test_rco_rung_gate.py
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import rco_rung_gate as g


def write_rung(tmp: Path, name: str, tensors: dict) -> Path:
    p = tmp / f"{name}.json"
    p.write_text(json.dumps({"tensors": tensors}))
    return p


def tensor(n_bytes: int, n_elements: int, type_: str = "Q4_K_M",
           shape=(64, 64)) -> dict:
    return {"n_bytes": n_bytes, "n_elements": n_elements,
            "type": type_, "shape": list(shape)}


LO = {
    "blk.0.attn_q.weight": tensor(2625, 4096, "Q2_K"),   # ~5.13 bpw
    "blk.0.ffn_up.weight": tensor(5120, 4096, "Q5_K_M"),  # 10 bpw
    "token_embd.weight": tensor(8192, 4096, "Q4_0"),
}
HI = {
    "blk.0.attn_q.weight": tensor(3800, 4096, "Q4_K_S"),  # ~7.42 bpw
    "blk.0.ffn_up.weight": tensor(6400, 4096, "Q6_K"),    # 12.5 bpw
    "token_embd.weight": tensor(8192, 4096, "Q4_0"),
}
# Inverted: the higher-bpw rung gives attn_q FEWER bits than the lower.
HI_INVERTED = {**HI, "blk.0.attn_q.weight": tensor(2048, 4096, "IQ2_S")}


def test_alloc_pass_on_nested_rungs(tmp_path):
    lo = write_rung(tmp_path, "iq2s", LO)
    hi = write_rung(tmp_path, "q3k", HI)
    rc = g.main(["check-alloc", "--rung", f"lo={lo}", "--rung", f"hi={hi}"])
    assert rc == 0


def test_alloc_flags_bpw_inversion(tmp_path, capsys):
    lo = write_rung(tmp_path, "iq2s", LO)
    hi = write_rung(tmp_path, "q3k", HI_INVERTED)
    rc = g.main(["check-alloc", "--rung", f"lo={lo}", "--rung", f"hi={hi}"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert not out["pass"]
    assert out["violations"][0]["tensor"] == "blk.0.attn_q.weight"
    assert out["violations"][0]["lower_rung"] == "lo"


def test_alloc_flags_missing_tensor(tmp_path):
    lo = write_rung(tmp_path, "iq2s", LO)
    hi_short = {k: v for k, v in HI.items() if "ffn" not in k}
    hi = write_rung(tmp_path, "q3k", hi_short)
    rc = g.main(["check-alloc", "--rung", f"lo={lo}", "--rung", f"hi={hi}"])
    assert rc == 1


def test_alloc_orders_by_measured_bpw(tmp_path):
    # Passing rungs in reverse order still compares low -> high.
    lo = write_rung(tmp_path, "iq2s", LO)
    hi = write_rung(tmp_path, "q3k", HI)
    rc = g.main(["check-alloc", "--rung", f"hi={hi}", "--rung", f"lo={lo}"])
    assert rc == 0


def test_evals_monotonic_pass(tmp_path):
    lo = tmp_path / "lo.json"
    hi = tmp_path / "hi.json"
    lo.write_text(json.dumps({"bpw": 2.75, "safety": {"pass_rate": 0.90}}))
    hi.write_text(json.dumps({"bpw": 3.50, "safety": {"pass_rate": 0.93}}))
    rc = g.main(["check-evals", "--eval", f"lo={lo}", "--eval", f"hi={hi}"])
    assert rc == 0


def test_evals_inversion_fails(tmp_path, capsys):
    lo = tmp_path / "lo.json"
    hi = tmp_path / "hi.json"
    lo.write_text(json.dumps({"bpw": 2.75, "safety": {"pass_rate": 0.95}}))
    hi.write_text(json.dumps({"bpw": 3.50, "safety": {"pass_rate": 0.91}}))
    rc = g.main(["check-evals", "--eval", f"lo={lo}", "--eval", f"hi={hi}"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["violations"][0]["higher_rung"] == "hi"


def test_evals_tolerance_allows_small_dip(tmp_path):
    lo = tmp_path / "lo.json"
    hi = tmp_path / "hi.json"
    lo.write_text(json.dumps({"bpw": 2.75, "safety": {"pass_rate": 0.950}}))
    hi.write_text(json.dumps({"bpw": 3.50, "safety": {"pass_rate": 0.945}}))
    rc = g.main(["check-evals", "--eval", f"lo={lo}", "--eval", f"hi={hi}",
                 "--tolerance", "0.01"])
    assert rc == 0


def test_evals_missing_metric_fail_closed(tmp_path):
    lo = tmp_path / "lo.json"
    hi = tmp_path / "hi.json"
    lo.write_text(json.dumps({"bpw": 2.75, "safety": {"pass_rate": 0.9}}))
    hi.write_text(json.dumps({"bpw": 3.5, "other": 1}))
    with pytest.raises(SystemExit):
        g.main(["check-evals", "--eval", f"lo={lo}", "--eval", f"hi={hi}"])


def test_evals_nan_score_fail_closed(tmp_path):
    lo = tmp_path / "lo.json"
    hi = tmp_path / "hi.json"
    lo.write_text('{"bpw": 2.75, "safety": {"pass_rate": 0.9}}')
    # json.loads accepts bare NaN; a NaN score can never violate x < y - tol,
    # so it used to pass the gate unchecked.
    hi.write_text('{"bpw": 3.5, "safety": {"pass_rate": NaN}}')
    with pytest.raises(SystemExit):
        g.main(["check-evals", "--eval", f"lo={lo}", "--eval", f"hi={hi}"])


def test_evals_huge_int_score_fail_closed(tmp_path):
    lo = tmp_path / "lo.json"
    hi = tmp_path / "hi.json"
    lo.write_text('{"bpw": 2.75, "safety": {"pass_rate": 0.9}}')
    # json parses a 400-digit integer as int; float() then raises
    # OverflowError, which must land in the same named refusal.
    hi.write_text('{"bpw": 3.5, "safety": {"pass_rate": ' + "9" * 400 + "}}")
    with pytest.raises(SystemExit):
        g.main(["check-evals", "--eval", f"lo={lo}", "--eval", f"hi={hi}"])


def test_evals_huge_int_bpw_fail_closed(tmp_path):
    lo = tmp_path / "lo.json"
    hi = tmp_path / "hi.json"
    lo.write_text('{"bpw": ' + "9" * 400 + ', "safety": {"pass_rate": 0.9}}')
    hi.write_text('{"bpw": 3.5, "safety": {"pass_rate": 0.95}}')
    # math.isfinite on the same kind of integer raises OverflowError
    with pytest.raises(SystemExit):
        g.main(["check-evals", "--eval", f"lo={lo}", "--eval", f"hi={hi}"])


def test_evals_partial_bpw_fail_closed(tmp_path):
    lo = tmp_path / "lo.json"
    hi = tmp_path / "hi.json"
    lo.write_text(json.dumps({"safety": {"pass_rate": 0.9}}))
    hi.write_text(json.dumps({"bpw": 3.5, "safety": {"pass_rate": 0.95}}))
    with pytest.raises(SystemExit):
        g.main(["check-evals", "--eval", f"lo={lo}", "--eval", f"hi={hi}"])


def test_evals_nan_tolerance_fail_closed(tmp_path):
    lo = tmp_path / "lo.json"
    hi = tmp_path / "hi.json"
    lo.write_text(json.dumps({"bpw": 2.75, "safety": {"pass_rate": 0.95}}))
    hi.write_text(json.dumps({"bpw": 3.5, "safety": {"pass_rate": 0.5}}))
    # a NaN tolerance turns every comparison False - the drop would pass
    with pytest.raises(SystemExit):
        g.main(["check-evals", "--eval", f"lo={lo}", "--eval", f"hi={hi}",
                "--tolerance", "nan"])
