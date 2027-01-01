"""Tests for scripts/gen83_populate_model_cards.py (Goal G54).

Verifies:
- Passing 3-family Gen-8.3 + Gen-8.2 bundles populate all three fact-only model
  cards (35B-A3B / 35B, 30B-Dense, 12B-Dense) matching both
  selfforge.model_card:TEMPLATE (verified by scripts/release_tag.py cards) and
  docs/model_cards/gen8.3/model_card.md byte-for-byte with zero subjective text.
- Missing, tied, regressed, low-canary, or contaminated receipts hold (exit 1)
  and write zero card files.
- On the current checkout, status reports honest hold/unpopulated state with
  verified non-eval provenance from committed Gen-8.3 configs/receipts, and
  verify-receipt rejects tampered JSON.
- negative-control passes all built-in controls.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import gen83_ci_gate as ci_gate  # noqa: E402
import gen83_populate_model_cards as populator  # noqa: E402
import release_tag as rt  # noqa: E402
from selfforge import model_card  # noqa: E402

SCAFFOLD = ROOT / "docs" / "model_cards" / "gen8.3" / "model_card.md"
COMMITTED_RECEIPT = ROOT / "data" / "receipts" / "gen83_model_cards_population_receipt.json"


def _make_config(root: Path, *, v4: int = 26, v5h: int = 26, canary: int = 48,
                 general: int = 5, leaks: int = 0, drop_candidate: str | None = None,
                 drop_baseline: str | None = None) -> Path:
    candidates: dict[str, str] = {}
    baselines: dict[str, str] = {}
    for family in ci_gate.FAMILIES:
        slug = family.lower()
        cand_rel = f"data/receipts/gen83/{slug}/receipt.json"
        base_rel = f"data/receipts/gen82/{slug}/receipt.json"
        candidates[family] = cand_rel
        baselines[family] = base_rel
        if family != drop_candidate:
            ci_gate._bundle(root / f"data/receipts/gen83/{slug}", family, "8.3",
                            v4=v4, v5h=v5h, canary=canary, general=general, leaks=leaks)
        if family != drop_baseline:
            ci_gate._bundle(root / f"data/receipts/gen82/{slug}", family, "8.2",
                            v4=20, v5h=20)
    cfg = {
        "schema": ci_gate.SCHEMA,
        "candidates": candidates,
        "baselines": baselines,
        "policy": dict(ci_gate.DEFAULT_POLICY),
    }
    cfg_path = root / "configs" / "gen83-promotion-ci.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg_path


def test_populate_writes_verified_cards_matching_template_and_scaffold(tmp_path, capsys):
    _make_config(tmp_path, v4=48, v5h=33, canary=49, general=5, leaks=0)
    out_dir = tmp_path / "cards-out"
    receipt_out = tmp_path / "population-receipt.json"

    rc = populator.main([
        "populate",
        "--repo", str(tmp_path),
        "--scaffold", str(SCAFFOLD),
        "--out-dir", str(out_dir),
        "--receipt-out", str(receipt_out),
    ])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["schema"] == populator.SCHEMA
    assert report["decision"] == "promote"
    assert report["populated"] is True
    assert receipt_out.is_file()

    # Standing cards layout verifies cleanly under release_tag.py cards.
    assert rt.main(["cards", "--facts-dir", str(out_dir)]) == 0
    cards_report = json.loads(capsys.readouterr().out)
    assert cards_report["verified"] is True

    # Combined-157 = 5 + 49 + 48 + 33 = 135.
    scaffold_text = SCAFFOLD.read_text(encoding="utf-8")
    for family, release_model in populator.RELEASE_MODEL.items():
        facts = model_card.facts_from_file(out_dir / f"{release_model}.facts.json", release_model)
        assert facts["candidate_score"] == 135
        assert facts["coding_canary"] == 49
        assert facts["prefix_leaks"] == 0

        release_card = (out_dir / release_model / "README.md").read_text(encoding="utf-8")
        assert model_card.verify(release_card, release_model, facts) == []
        assert model_card.banned_text(release_card) is None

        gen83_card = (out_dir / "gen8.3" / f"{family}.md").read_text(encoding="utf-8")
        expected_scaffold = populator.render_scaffold_block(
            scaffold_text, family,
            candidate_score=135, canary_passed=49, prefix_leaks=0,
        )
        assert gen83_card == expected_scaffold
        assert gen83_card == release_card.replace(
            f"# SelfForge-{release_model}\n", f"# SelfForge-{family}\n", 1
        )


@pytest.mark.parametrize(
    ("name", "kwargs", "want_substr"),
    [
        ("missing-candidate", {"drop_candidate": "12B-Dense"}, "no candidate receipt"),
        ("missing-baseline", {"drop_baseline": "30B-Dense"}, "missing Gen-8.2 receipt"),
        ("canary-47", {"canary": 47}, "below 48/50"),
        ("optbench-v4-tie", {"v4": 20}, "not a strict win"),
        ("optbench-v5h-regression", {"v5h": 19}, "solve-count regression"),
        ("prefix-leak", {"leaks": 1}, "zero hits"),
    ],
)
def test_populate_holds_and_writes_no_cards_on_gate_failure(tmp_path, capsys, name, kwargs, want_substr):
    _make_config(tmp_path, **kwargs)
    out_dir = tmp_path / f"out-{name}"

    rc = populator.main([
        "populate",
        "--repo", str(tmp_path),
        "--scaffold", str(SCAFFOLD),
        "--out-dir", str(out_dir),
    ])
    assert rc == 1
    report = json.loads(capsys.readouterr().out)
    assert report["decision"] == "hold"
    assert report["populated"] is False
    assert any(want_substr in reason for reason in report["blocked"]), report["blocked"]
    assert not out_dir.exists()


def test_populate_refuses_existing_out_dir(tmp_path, capsys):
    _make_config(tmp_path)
    out_dir = tmp_path / "already-here"
    out_dir.mkdir()
    rc = populator.main([
        "populate",
        "--repo", str(tmp_path),
        "--scaffold", str(SCAFFOLD),
        "--out-dir", str(out_dir),
    ])
    assert rc == 2


def test_status_on_checkout_reports_honest_hold_and_verified_provenance(capsys):
    rc = populator.main(["status", "--repo", str(ROOT)])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["schema"] == populator.SCHEMA
    assert report["decision"] == "hold"
    assert report["populated"] is False
    assert set(report["families"]) == set(populator.FAMILIES)
    for family in populator.FAMILIES:
        entry = report["families"][family]
        assert entry["base_model"]["repo"]
        assert entry["training_corpus"]["sha256"]
        assert entry["forge_run"]["forge_job_id"].startswith("dh-")
        assert entry["promotion_gate"]["state"] == "unevaluated"
        assert entry["standing_card"]["verified_gen83_eval"] is False


def test_committed_receipt_verifies_and_rejects_tampering(tmp_path, capsys):
    assert COMMITTED_RECEIPT.is_file(), "committed population receipt is missing"
    raw = COMMITTED_RECEIPT.read_text(encoding="utf-8")
    for private in ("/home/", "/Users/", "/tmp/"):
        assert private not in raw
    assert populator.main(["verify-receipt", str(COMMITTED_RECEIPT), "--repo", str(ROOT)]) == 0

    tampered = json.loads(raw)
    tampered["populated"] = True
    bad_path = tmp_path / "tampered.json"
    bad_path.write_text(json.dumps(tampered, indent=2) + "\n", encoding="utf-8")
    assert populator.main(["verify-receipt", str(bad_path), "--repo", str(ROOT)]) == 1


def test_negative_control_passes(capsys):
    assert populator.main(["negative-control"]) == 0
    out = capsys.readouterr().out
    assert "ok honest-promote" in out
    assert "ok prefix-leak" in out
