"""Contract-bound ./sandbox probes verifier (ArtRL Gen-8 port)."""
import json
import os
import stat
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "scripts"))
from verifier_probes import (
    SemanticProbeContract,
    SemanticProbeMisses,
    load_probe_contract,
    verify_probes,
)

_QUOTE = "the program must print the sorted unique words"
_FAKE_SANDBOX = """#!/bin/sh
cmd="$1"
case "$cmd" in
  reset|down) exit 0 ;;
  exec) printf '%s' "$2" > run/last-script.txt; exit 0 ;;
  grade) grep -q FAIL run/last-script.txt && exit 1; exit 0 ;;
esac
exit 0
"""


def _pkg(root: Path, *, cases=1, write_scripts=("correct", "wrong-1"),
         instruction=_QUOTE, quote=_QUOTE) -> Path:
    pkg = root / "pkg"
    probes = pkg / "run" / "verifier-probes"
    probes.mkdir(parents=True)
    (pkg / "instruction.md").write_text(instruction)
    contract = {
        "cases": [
            {
                "requirement": "sorted unique words",
                "wrong_behavior": "unsorted output",
                "expected_failure": "order is wrong",
                "quote": quote,
                "source": "instruction.md",
            }
            for _ in range(cases)
        ]
    }
    (probes / "contract.json").write_text(json.dumps(contract))
    for name in write_scripts:
        marker = "FAIL" if name.startswith("wrong-") else "PASS"
        (probes / f"{name}.sh").write_text(f"#!/bin/sh\n# {marker}\ntrue\n")
    sandbox = pkg / "sandbox"
    sandbox.write_text(_FAKE_SANDBOX)
    sandbox.chmod(sandbox.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)
    return pkg


def test_contract_missing_is_a_contract_error(tmp_path):
    with pytest.raises(SemanticProbeContract):
        load_probe_contract(tmp_path / "pkg")


def test_contract_quote_must_appear_in_source(tmp_path):
    p = _pkg(tmp_path, quote="a sentence the task never states anywhere")
    with pytest.raises(SemanticProbeContract, match="quote"):
        load_probe_contract(p)


def test_contract_rejects_source_outside_public_files(tmp_path):
    p = _pkg(tmp_path)
    contract = json.loads(
        (p / "run" / "verifier-probes" / "contract.json").read_text()
    )
    contract["cases"][0]["source"] = "../secret/answer.txt"
    (p / "run" / "verifier-probes" / "contract.json").write_text(
        json.dumps(contract)
    )
    with pytest.raises(SemanticProbeContract):
        load_probe_contract(p)


def test_contract_requires_script_per_case(tmp_path):
    # Two declared cases but only one wrong-*.sh on disk.
    p = _pkg(tmp_path / "a", cases=2, write_scripts=("correct", "wrong-1"))
    with pytest.raises(SemanticProbeContract, match="no script"):
        load_probe_contract(p)
    # Extra script with no declared case is also refused.
    p = _pkg(
        tmp_path / "b", cases=1,
        write_scripts=("correct", "wrong-1", "wrong-9"),
    )
    with pytest.raises(SemanticProbeContract, match="no case declares"):
        load_probe_contract(p)


def test_contract_rejects_duplicate_or_empty_scripts(tmp_path):
    p = _pkg(tmp_path)
    probes = p / "run" / "verifier-probes"
    same = "#!/bin/sh\ntrue\n"
    (probes / "correct.sh").write_text(same)
    (probes / "wrong-1.sh").write_text(same)
    with pytest.raises(SemanticProbeContract, match="distinct"):
        load_probe_contract(p)


def test_replay_passes_when_grades_match(tmp_path):
    p = _pkg(tmp_path)
    verify_probes(p, dict(os.environ), 30, down_own=True)
    log = p / "run" / "verifier-probe-results.jsonl"
    records = [
        json.loads(line)
        for line in log.read_text().splitlines()
    ]
    # The run-level terminal record (no case); down_own cleanup lines follow it.
    terminal = [r for r in records if r.get("case") is None]
    assert terminal[-1]["status"] == "passed"


def test_replay_misses_when_wrong_case_grades_zero(tmp_path):
    p = _pkg(tmp_path)
    # The "wrong" control now passes the grader: a semantic miss. Kept distinct
    # from correct.sh (the contract refuses identical scripts).
    (p / "run" / "verifier-probes" / "wrong-1.sh").write_text(
        "#!/bin/sh\n# PASS variant-b\ntrue\n"
    )
    with pytest.raises(SemanticProbeMisses):
        verify_probes(p, dict(os.environ), 30, down_own=True)


def test_replay_misses_when_correct_case_fails(tmp_path):
    p = _pkg(tmp_path)
    (p / "run" / "verifier-probes" / "correct.sh").write_text(
        "#!/bin/sh\n# FAIL variant-b\ntrue\n"
    )
    with pytest.raises(SemanticProbeMisses):
        verify_probes(p, dict(os.environ), 30, down_own=True)
