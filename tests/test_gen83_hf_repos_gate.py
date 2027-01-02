"""Tests for the G54 Gen-8.3 HF live-repos and fact-only card CI gate."""
from __future__ import annotations

from decimal import Decimal
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import gen83_hf_repos_gate as gate  # noqa: E402
from selfforge import model_card  # noqa: E402

WORKFLOW = REPO_ROOT / ".github" / "workflows" / "gen83-hf-repos-gate.yml"
CONFIG_FILE = REPO_ROOT / "configs" / "gen83-hf-repos.json"
RECEIPT_FILE = REPO_ROOT / "data" / "receipts" / "gen83_hf_repos_receipt.json"


def _valid_card(model: str, score: str = "84.5", canary: int = 49, leaks: int = 0) -> str:
    facts = model_card.facts_of({
        "model": model,
        "candidate_score": Decimal(score),
        "coding_canary": canary,
        "prefix_leaks": leaks,
    })
    return model_card.render(facts)


def _valid_repo_map() -> dict[str, dict]:
    return {
        repo_id: {
            "api_status": 200,
            "api_body": {"id": repo_id, "private": False, "sha": f"{index:040x}"},
            "card_status": 200,
            "card_body": _valid_card(model) + "\n",
        }
        for index, (_, repo_id, model) in enumerate(gate.PINNED_REPOS, start=1)
    }


def _git_env() -> dict[str, str]:
    return {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}


def _git_init(repo: Path) -> None:
    env = _git_env()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, env=env, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, env=env, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, env=env, check=True, capture_output=True)


def _git_commit(repo: Path, msg: str) -> None:
    env = _git_env()
    subprocess.run(["git", "add", "."], cwd=repo, env=env, check=True, capture_output=True)
    subprocess.run(["git", "commit", "--no-verify", "-m", msg], cwd=repo, env=env, check=True, capture_output=True)


# --- Fact-only card schema gate ---


@pytest.mark.parametrize("model", ["12B-Dense", "30B-Dense", "35B"])
def test_verify_live_card_accepts_rendered_fact_only_card(model: str):
    card = _valid_card(model, score="85.25", canary=49, leaks=0)
    facts, problems = gate.verify_live_card(card, model)
    assert problems == []
    assert facts == {
        "model": model,
        "parameters": model.split("-")[0],
        "architecture": "Mixture of experts" if model == "35B" else "Dense",
        "candidate_score": "85.25",
        "coding_canary": 49,
        "canary_n": 50,
        "prefix_leaks": 0,
    }
    # A single trailing newline from git/HF raw download is accepted.
    facts_nl, problems_nl = gate.verify_live_card(card + "\n", model)
    assert problems_nl == []
    assert facts_nl == facts


@pytest.mark.parametrize(
    "mutator,expected_substr",
    [
        (lambda c: "---\nlicense: apache-2.0\n---\n" + c, "fact-only"),
        (lambda c: c.replace("\n\n## Measured benchmarks", "\n- License: Apache-2.0\n\n## Measured benchmarks"), "fact-only"),
        (lambda c: c.replace("\n\n## Usage", "\n| Extra metric | 1 |\n\n## Usage"), "fact-only"),
        (lambda c: c + "\n\nNote: disclaimer about experimental weights.", "banned card text"),
        (lambda c: c + "\n\nSee PR 685 for details.", "banned card text"),
        (lambda c: c.replace("84.5", "{{candidate_score}}"), "candidate_score"),
        (lambda c: c.replace("49/50", "51/50"), "coding_canary"),
        (lambda c: c.replace("| Prefix leaks | 0 |", "| Prefix leaks | -1 |"), "prefix_leaks"),
        (lambda c: c.replace("84.5", "NaN"), "candidate_score"),
        (lambda c: c.replace("# SelfForge-12B-Dense", "# SelfForge-30B-Dense"), "headings"),
        (lambda c: c + "\n\n", "fact-only"),
    ],
)
def test_verify_live_card_rejects_schema_violations(mutator, expected_substr: str):
    bad_card = mutator(_valid_card("12B-Dense"))
    facts, problems = gate.verify_live_card(bad_card, "12B-Dense")
    assert facts is None
    assert problems
    assert any(expected_substr in p for p in problems), problems


# --- Config anti-tampering ---


def test_load_config_accepts_pinned_config():
    cfg = gate.load_config(CONFIG_FILE.read_text(encoding="utf-8"), str(CONFIG_FILE))
    assert cfg["hf_base_url"] == "https://huggingface.co"
    assert [r["repo_id"] for r in cfg["repos"]] == [
        "joshua-swarren/selfforge-gen83-12B-dense",
        "joshua-swarren/selfforge-gen83-30B-dense",
        "joshua-swarren/selfforge-gen83-35B-A3B-moe",
    ]


@pytest.mark.parametrize(
    "tamper",
    [
        lambda d: d.update(hf_base_url="http://127.0.0.1:9999"),
        lambda d: d["repos"].pop("35B-A3B"),
        lambda d: d["repos"]["12B-Dense"].update(repo_id="attacker/fake-12B"),
        lambda d: d["repos"]["35B-A3B"].update(model="12B-Dense"),
        lambda d: d.update(receipt="../outside.json"),
    ],
)
def test_load_config_refuses_tampering(tamper):
    raw = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    tamper(raw)
    with pytest.raises(ValueError):
        gate.load_config(json.dumps(raw), "tampered")


# --- End-to-end HTTP check against mock HF server ---


def test_check_all_three_live_and_valid_passes_and_writes_receipt(tmp_path: Path):
    receipt_out = tmp_path / "receipt.json"
    with gate.mock_hf_server(_valid_repo_map()) as base_url:
        receipt = gate.evaluate_all_repos(base_url=base_url, recorded_base_url=gate.HF_BASE_URL)
    assert receipt["passed"] is True
    assert receipt["decision"] == "pass"
    assert receipt["all_live"] is True
    assert receipt["all_schema_passed"] is True
    assert receipt["failed_repos"] == []
    assert [r["repo_id"] for r in receipt["repos"]] == [
        "joshua-swarren/selfforge-gen83-12B-dense",
        "joshua-swarren/selfforge-gen83-30B-dense",
        "joshua-swarren/selfforge-gen83-35B-A3B-moe",
    ]
    assert gate.verify_receipt(receipt) == []
    receipt_out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    assert gate.main(["verify-receipt", str(receipt_out)]) == 0


@pytest.mark.parametrize(
    "repo_id,patch_entry,want_problem",
    [
        ("joshua-swarren/selfforge-gen83-12B-dense", {"api_status": 404, "api_body": {"error": "Not found"}}, "HTTP 404"),
        ("joshua-swarren/selfforge-gen83-30B-dense", {"api_status": 401, "api_body": {"error": "Unauthorized"}}, "HTTP 401"),
        (
            "joshua-swarren/selfforge-gen83-35B-A3B-moe",
            {"api_body": {"id": "joshua-swarren/selfforge-gen83-35B-A3B-moe", "private": True, "sha": "3" * 40}},
            "private",
        ),
        (
            "joshua-swarren/selfforge-gen83-12B-dense",
            {"api_body": {"id": "someone-else/other-repo", "private": False, "sha": "1" * 40}},
            "repo id mismatch",
        ),
        ("joshua-swarren/selfforge-gen83-30B-dense", {"card_status": 404, "card_body": "Not found"}, "README.md returned HTTP 404"),
        (
            "joshua-swarren/selfforge-gen83-35B-A3B-moe",
            {"card_body": "---\nlicense: apache-2.0\n---\n" + _valid_card("35B")},
            "fact-only",
        ),
    ],
)
def test_check_fails_when_any_repo_or_card_is_invalid(repo_id: str, patch_entry: dict, want_problem: str):
    repos = _valid_repo_map()
    repos[repo_id].update(patch_entry)
    with gate.mock_hf_server(repos) as base_url:
        receipt = gate.evaluate_all_repos(base_url=base_url, recorded_base_url=gate.HF_BASE_URL)
    assert receipt["passed"] is False
    assert receipt["decision"] == "hold"
    assert receipt["failed_repos"] == [repo_id]
    row = next(r for r in receipt["repos"] if r["repo_id"] == repo_id)
    assert row["passed"] is False
    assert any(want_problem in p for p in row["problems"]), row["problems"]
    assert gate.verify_receipt(receipt) == []


# --- Receipt verification ---


def test_verify_receipt_rejects_forged_pass_and_missing_repo():
    repos = _valid_repo_map()
    repos["joshua-swarren/selfforge-gen83-12B-dense"]["api_status"] = 401
    with gate.mock_hf_server(repos) as base_url:
        receipt = gate.evaluate_all_repos(base_url=base_url, recorded_base_url=gate.HF_BASE_URL)
    assert gate.verify_receipt(receipt) == []

    forged = json.loads(json.dumps(receipt))
    forged["passed"] = True
    forged["decision"] = "pass"
    assert gate.verify_receipt(forged)

    dropped = json.loads(json.dumps(receipt))
    dropped["repos"].pop()
    assert gate.verify_receipt(dropped)


# --- PR diff-scoped vs strict CLI behavior ---


def test_pr_mode_holds_when_publishing_surface_changes_or_receipt_claims_pass(tmp_path: Path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git_init(repo)
    (repo / "configs").mkdir()
    (repo / "configs" / "gen83-hf-repos.json").write_text(CONFIG_FILE.read_text(encoding="utf-8"), encoding="utf-8")
    (repo / "data" / "receipts").mkdir(parents=True)

    # All 3 repos missing on mock HF
    missing_map = _valid_repo_map()
    for entry in missing_map.values():
        entry["api_status"] = 401
        entry["api_body"] = {"error": "Unauthorized"}

    with gate.mock_hf_server(missing_map) as base_url:
        pending_receipt = gate.evaluate_all_repos(base_url=base_url, recorded_base_url=gate.HF_BASE_URL)
        (repo / "data" / "receipts" / "gen83_hf_repos_receipt.json").write_text(
            json.dumps(pending_receipt, indent=2) + "\n", encoding="utf-8"
        )
        _git_commit(repo, "base")

        # Unrelated change on PR -> honest pending (exit 0), strict -> hold (exit 1)
        (repo / "README_unrelated.txt").write_text("hi\n", encoding="utf-8")
        _git_commit(repo, "unrelated")
        monkeypatch.setattr(gate, "_LIVE_BASE_URL_OVERRIDE", base_url)
        assert gate.main(["check", "--repo", str(repo), "--base", "HEAD~1"]) == 0
        assert gate.main(["check", "--repo", str(repo), "--strict"]) == 1

        # Touching Gen-8.3 publishing surface -> MUST HOLD (exit 1)
        (repo / "docs" / "model_cards" / "gen8.3").mkdir(parents=True)
        (repo / "docs" / "model_cards" / "gen8.3" / "model_card.md").write_text("edit\n", encoding="utf-8")
        _git_commit(repo, "touch publishing surface")
        assert gate.main(["check", "--repo", str(repo), "--base", "HEAD~1"]) == 1

        # Committed receipt claiming pass while live HF repos are missing -> MUST HOLD (exit 1)
        with gate.mock_hf_server(_valid_repo_map()) as passing_url:
            passing_receipt = gate.evaluate_all_repos(base_url=passing_url, recorded_base_url=gate.HF_BASE_URL)
        (repo / "data" / "receipts" / "gen83_hf_repos_receipt.json").write_text(
            json.dumps(passing_receipt, indent=2) + "\n", encoding="utf-8"
        )
        _git_commit(repo, "claim pass in receipt")
        assert gate.main(["check", "--repo", str(repo), "--base", "HEAD~1"]) == 1


# --- Negative control, committed receipt, and workflow wiring ---


def test_negative_control_passes():
    assert gate.main(["negative-control"]) == 0


def test_committed_receipt_is_valid_and_lists_all_three_repos():
    data = json.loads(RECEIPT_FILE.read_text(encoding="utf-8"))
    assert gate.verify_receipt(data) == []
    assert [r["repo_id"] for r in data["repos"]] == [
        "joshua-swarren/selfforge-gen83-12B-dense",
        "joshua-swarren/selfforge-gen83-30B-dense",
        "joshua-swarren/selfforge-gen83-35B-A3B-moe",
    ]


def test_workflow_wires_negative_control_live_check_and_receipt_upload():
    wf = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    triggers = wf.get("on") or wf.get(True)
    assert "pull_request" in triggers
    assert "workflow_dispatch" in triggers
    assert "schedule" in triggers
    assert wf["permissions"] == {"contents": "read"}
    steps = [s for job in wf["jobs"].values() for s in job.get("steps", [])]
    runs = "\n".join(s.get("run", "") for s in steps)
    assert "scripts/gen83_hf_repos_gate.py negative-control" in runs
    assert "scripts/gen83_hf_repos_gate.py verify-receipt" in runs
    assert "scripts/gen83_hf_repos_gate.py check" in runs
    assert "--receipt-out" in runs
    assert any(s.get("uses", "").startswith("actions/upload-artifact@") for s in steps)
