"""The G43 fixed fact-only model-card template and its zero-manual-edits CI.

Covers selfforge/model_card.py (the fixed template, the fact set, the lint,
the byte-verify), the ``cards`` command of scripts/release_tag.py against the
committed standing cards for all three models, and the workflow wiring that
runs the verification in CI.
"""
import hashlib
import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import release_tag as rt  # noqa: E402
from selfforge import model_card, rsi  # noqa: E402
FACTS_DIR = ROOT / "data" / "model-cards"
WORKFLOW = ROOT / ".github" / "workflows" / "g43-hf-release-tag.yml"
CI = ROOT / ".github" / "workflows" / "ci.yml"
HONEST = {"model": "35B", "candidate_score": 81.5, "coding_canary": 48, "prefix_leaks": 0}


@pytest.fixture
def model():
    """The card under test; parametrized tests override it with their model."""
    return "35B"


@pytest.fixture
def facts(model):
    return model_card.facts_from_file(FACTS_DIR / f"{model}.facts.json", model)


@pytest.fixture
def facts_dir(tmp_path):
    """A copy of the committed standing cards the tests may mutate."""
    target = tmp_path / "model-cards"
    target.mkdir()
    for path in FACTS_DIR.iterdir():
        if path.is_file():
            (target / path.name).write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            (target / path.name).mkdir()
            for card in path.iterdir():
                (target / path.name / card.name).write_text(
                    card.read_text(encoding="utf-8"), encoding="utf-8")
    return target


# ---------------------------------------------------------------- template

def test_the_template_renders_the_documented_card():
    card = model_card.render(model_card.facts_of(HONEST | {"candidate_score": Decimal("81.5")}))
    assert card.startswith("# SelfForge-35B\n\n## Specifications")
    assert "- Parameters: 35B" in card and "- Architecture: Mixture of experts" in card
    assert "| Candidate score | 81.5 |" in card
    assert "| Coding canary | 48/50 |" in card and "| Prefix leaks | 0 |" in card
    assert card.endswith('llama-cli -m ./model.gguf -p "Write a Python factorial function."\n```')
    assert card == rsi.render_card(HONEST | {"candidate_score": Decimal("81.5")})


@pytest.mark.parametrize("model", rsi.MODELS)
def test_every_model_renders_the_fixed_sections(facts, model):
    card = model_card.render(facts)
    assert [line for line in card.splitlines() if line.startswith("#")] == [
        f"# SelfForge-{model}", *model_card.CARD_HEADINGS]
    assert model_card.lint(card, model) == []
    assert model_card.verify(card, model, facts) == []


@pytest.mark.parametrize("model,parameters,architecture", [
    ("30B-Dense", "30B", "Dense"),
    ("35B", "35B", "Mixture of experts"),
    ("12B-Dense", "12B", "Dense"),
])
def test_the_fixed_per_model_facts_come_from_the_model(model, parameters, architecture, facts):
    assert facts["parameters"] == parameters
    assert facts["architecture"] == architecture
    assert facts["canary_n"] == rsi.CANARY_N


def test_render_takes_exactly_the_fact_set(facts):
    extra = dict(facts, provenance="PR #123")
    with pytest.raises(ValueError, match="takes exactly"):
        model_card.render(extra)
    missing = {k: v for k, v in facts.items() if k != "architecture"}
    with pytest.raises(ValueError, match="takes exactly"):
        model_card.render(missing)


def test_facts_refuse_a_model_outside_the_three():
    with pytest.raises(ValueError, match="model must be one of"):
        model_card.facts_of(HONEST | {"model": "SelfForge-135B"})


def test_banned_text_scans_text_that_holds_several_cards():
    clean = "\n\n".join(model_card.render(model_card.facts_from_file(
        FACTS_DIR / f"{m}.facts.json", m)) for m in rsi.MODELS)
    assert model_card.banned_text(clean) is None
    assert model_card.banned_text(clean + "\nSee PR #123.") == "#123"


@pytest.mark.parametrize("change", [
    {"candidate_score": True},
    {"candidate_score": "81.5"},
    {"coding_canary": True},
    {"coding_canary": 51},
    {"prefix_leaks": -1},
    {"prefix_leaks": True},
])
def test_facts_refuse_untrustworthy_measurements(change):
    with pytest.raises(ValueError):
        model_card.facts_of(HONEST | change)


# ------------------------------------------------------------ fact sheets

def test_the_committed_fact_sheets_carry_the_three_models():
    for model in rsi.MODELS:
        facts = model_card.facts_from_file(FACTS_DIR / f"{model}.facts.json", model)
        assert facts["model"] == model
        assert facts["candidate_score"] == Decimal("81.5")
        assert facts["coding_canary"] == 48 and facts["prefix_leaks"] == 0


def test_a_fact_sheet_refuses_anything_but_the_fixed_fields(facts_dir, model="35B"):
    path = facts_dir / f"{model}.facts.json"
    good = json.loads(path.read_text(encoding="utf-8"))

    def broken(payload):
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            model_card.facts_from_file(path, model)

    broken(good | {"notes": "added by hand"})
    trimmed = dict(good)
    del trimmed["facts_source"]
    broken(trimmed)
    broken(good | {"schema": "another-schema/9"})
    broken(good | {"model": "12B-Dense"})
    broken(good | {"facts_source": "  "})
    path.write_text('{"schema": "selfforge-model-card-facts/1", "schema": "selfforge-model-card-facts/1"}',
                    encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        model_card.facts_from_file(path, model)


def test_a_fact_sheet_refuses_nan_and_a_missing_file(facts_dir):
    path = facts_dir / "35B.facts.json"
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")),
                                "candidate_score": "NaN"}).replace('"NaN"', "NaN"), encoding="utf-8")
    with pytest.raises(ValueError):
        model_card.facts_from_file(path, "35B")
    with pytest.raises(OSError):
        model_card.facts_from_file(facts_dir / "nope.facts.json", "35B")


# ------------------------------------------------------------------ verify

def test_verify_names_a_manual_edit_and_keeps_the_lint(facts):
    card = model_card.render(facts)
    edited = card.replace("## Usage", "## Limitations")
    assert model_card.verify(edited, facts["model"], facts) == [
        "headings are not the fixed card sections",
        "banned card text: 'Limitations'",
        "card is not the fixed template's rendering of the facts",
    ]
    assert model_card.verify(card + "\n", facts["model"], facts) == [
        "card is not the fixed template's rendering of the facts",
    ]
    assert model_card.verify(card + "\nSorry, experimental only.\n", facts["model"], facts) == [
        "banned card text: 'Sorry'",
        "card is not the fixed template's rendering of the facts",
    ]


# ------------------------------------------------------- the cards command

def test_cards_verify_the_committed_three_models(capsys):
    assert rt.main(["cards"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["verified"] is True and report["template"] == "selfforge.model_card:TEMPLATE"
    assert sorted(report["models"]) == sorted(rsi.MODELS)
    for model, entry in report["models"].items():
        assert entry["problems"] == []
        committed = (FACTS_DIR / model / "README.md").read_text(encoding="utf-8")
        assert entry["sha256"] == hashlib.sha256(committed.encode("utf-8")).hexdigest()


def test_cards_out_dir_writes_exactly_the_committed_bytes(tmp_path, capsys):
    out = tmp_path / "renders"
    assert rt.main(["cards", "--out-dir", str(out)]) == 0
    for model in rsi.MODELS:
        rendered = (out / model / "README.md").read_text(encoding="utf-8")
        committed = (FACTS_DIR / model / "README.md").read_text(encoding="utf-8")
        assert rendered == committed
    # an existing directory is refused: the renders must never mix runs
    assert rt.main(["cards", "--out-dir", str(out)]) == 2
    out2 = tmp_path / "other"
    out2.mkdir()
    assert rt.main(["cards", "--out-dir", str(out2)]) == 2


def test_a_hand_edited_card_fails_verification(facts_dir, capsys, model="35B"):
    card_path = facts_dir / model / "README.md"
    card_path.write_text(card_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert rt.main(["cards", "--facts-dir", str(facts_dir)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["verified"] is False
    assert report["models"][model]["problems"] == [
        "card is not the fixed template's rendering of the facts"]
    # the other two models still verify: the finding names exactly the edit
    for other in rsi.MODELS:
        if other != model:
            assert report["models"][other]["problems"] == []


def test_template_drift_fails_verification(facts_dir, capsys, monkeypatch):
    monkeypatch.setattr(model_card, "TEMPLATE", model_card.TEMPLATE + "\nFine print.")
    assert rt.main(["cards", "--facts-dir", str(facts_dir)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert all(entry["problems"] for entry in report["models"].values())


@pytest.mark.parametrize("anchor,extra", [
    ("\n\n## Measured benchmarks", "\n- License: Apache-2.0"),
    ("\n\n## Usage", "\n| Training cost | {candidate_score} |"),
    ("# SelfForge-", "---\nlicense: apache-2.0\n---\n"),
])
def test_cards_refuse_unlisted_fields_even_after_regeneration(facts_dir, capsys, monkeypatch, anchor, extra):
    template = model_card.TEMPLATE.replace(anchor, extra + anchor, 1)
    monkeypatch.setattr(model_card, "TEMPLATE", template)
    for model in rsi.MODELS:
        facts = model_card.facts_from_file(facts_dir / f"{model}.facts.json", model)
        (facts_dir / model / "README.md").write_text(model_card.render(facts), encoding="utf-8")

    assert rt.main(["cards", "--facts-dir", str(facts_dir)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["verified"] is False
    assert all(
        any("pinned fact-only schema" in problem for problem in entry["problems"])
        for entry in report["models"].values()
    )


def test_a_missing_or_broken_fact_sheet_is_refused(facts_dir, capsys):
    (facts_dir / "12B-Dense" / "README.md").unlink()
    assert rt.main(["cards", "--facts-dir", str(facts_dir)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert any("missing committed card" in problem
               for problem in report["models"]["12B-Dense"]["problems"])

    (facts_dir / "30B-Dense.facts.json").unlink()
    assert rt.main(["cards", "--facts-dir", str(facts_dir)]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["models"]["30B-Dense"]["problems"]


# ------------------------------------------------------ pipeline parity

@pytest.mark.parametrize("model", rsi.MODELS)
def test_the_release_path_renders_the_same_card_the_template_commits(model):
    """The gated release (rsi.render_card) and the standing cards cannot drift:
    a promoted candidate's card is the fixed template's rendering, so the CI
    verification covers what publish writes."""
    receipt = HONEST | {"model": model, "candidate_score": Decimal("81.5")}
    facts = dict(model_card.facts_of(receipt))
    assert rsi.render_card(receipt) == model_card.render(facts)
    committed = (FACTS_DIR / model / "README.md").read_text(encoding="utf-8")
    assert rsi.card_problems(committed, model) == []


# ------------------------------------------------------------- CI wiring

def _step_named(doc, name):
    for job in doc["jobs"].values():
        for step in job.get("steps", []):
            if step.get("name") == name:
                return step
    return None


def test_the_release_workflow_verifies_the_cards_before_trusting_a_release():
    wf = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    step = _step_named(wf, "The fixed template renders all three model cards with zero manual edits")
    assert step is not None and step["run"] == "python3 scripts/release_tag.py cards"
    gate_names = {s.get("name") for s in wf["jobs"]["gate"]["steps"]}
    assert step["name"] in gate_names  # the gate job verifies before any release


def test_ci_runs_the_card_verification():
    ci = yaml.safe_load(CI.read_text(encoding="utf-8"))
    steps = [s for job in ci["jobs"].values() for s in job.get("steps", [])]
    card_steps = [s for s in steps if s.get("name", "").startswith("G43 model cards")]
    assert len(card_steps) == 1
    assert card_steps[0]["run"] == "python3 scripts/release_tag.py cards"
