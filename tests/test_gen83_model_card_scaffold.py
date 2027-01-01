"""The Gen-8.3 model card scaffold stays aligned with the release renderer.

docs/model_cards/gen8.3/model_card.md holds one placeholder card per
promotion-gate family. These tests verify the structure is ready for
population after promotion: the fixed heading order, the fact-only card text,
measurement cells that stay placeholders, and byte equality with
``rsi.render_card`` once the placeholders carry sample receipt values.
"""
from decimal import Decimal
import re
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import gen83_compare_and_promote as gate  # noqa: E402
from selfforge import model_card, rsi  # noqa: E402

SCAFFOLD = ROOT / "docs" / "model_cards" / "gen8.3" / "model_card.md"
# Goal order, flagship first; the same set as the promotion gate's FAMILIES.
FAMILIES = ("35B-A3B", "30B-Dense", "12B-Dense")
# rsi.MODELS names the flagship "35B" while the Gen-8.3 gate says "35B-A3B".
RELEASE_MODEL = {"35B-A3B": "35B", "30B-Dense": "30B-Dense", "12B-Dense": "12B-Dense"}
SAMPLE = {"candidate_score": "81.5", "canary_passed": "48", "prefix_leaks": "0"}
PLACEHOLDER_CELL = re.compile(r"^\{\{[a-z_]+\}\}(/50)?$")
HEADING = re.compile(r"^#+ .+$", re.M)


def _text() -> str:
    return SCAFFOLD.read_text(encoding="utf-8")


def _block(text: str, family: str) -> str:
    """One family's card block: its heading through the line before the next."""
    lines = text.splitlines()
    start = lines.index(f"# SelfForge-{family}")
    after = [i for i in range(start + 1, len(lines)) if lines[i].startswith("# ")]
    return "\n".join(lines[start:after[0] if after else len(lines)]).rstrip("\n")


def test_headings_follow_the_fixed_card_sections():
    expected = ["# SelfForge Gen-8.3 model cards", "## How population works", "## Verification"]
    for family in FAMILIES:
        expected += [f"# SelfForge-{family}", *rsi.CARD_HEADINGS]
    assert HEADING.findall(_text()) == expected


def test_families_match_the_promotion_gate_and_release_names():
    assert set(FAMILIES) == set(gate.FAMILIES)
    assert {RELEASE_MODEL[family] for family in FAMILIES} <= set(rsi.MODELS)


def test_scaffold_text_passes_the_fact_only_card_lint():
    text = _text()
    assert model_card.banned_text(text) is None
    for family in FAMILIES:
        assert rsi.card_problems(_block(text, family), family) == []


def test_measurement_cells_stay_placeholders():
    for family in FAMILIES:
        section = _block(_text(), family).split("## Measured benchmarks", 1)[1].split("## Usage", 1)[0]
        rows = [row for row in section.splitlines()
                if row.startswith("| ") and "Metric" not in row and "---" not in row]
        assert [row.split("|")[1].strip() for row in rows] == [
            "Candidate score", "Coding canary", "Prefix leaks"]
        cells = [row.split("|")[2].strip() for row in rows]
        assert all(PLACEHOLDER_CELL.match(cell) for cell in cells), cells


def test_populated_blocks_match_render_card_byte_for_byte():
    for family in FAMILIES:
        populated = _block(_text(), family)
        for name, value in SAMPLE.items():
            populated = populated.replace("{{" + name + "}}", value)
        card = rsi.render_card({"model": RELEASE_MODEL[family],
                                "candidate_score": Decimal(SAMPLE["candidate_score"]),
                                "coding_canary": int(SAMPLE["canary_passed"]),
                                "prefix_leaks": int(SAMPLE["prefix_leaks"])})
        assert populated == card.replace(f"# SelfForge-{RELEASE_MODEL[family]}\n",
                                         f"# SelfForge-{family}\n")
