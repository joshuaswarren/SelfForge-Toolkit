"""Non-finite acceptance evidence must not reach the tau report or the
speedup estimates: json.loads admits the bare Infinity/NaN literals, and an
inf accepted-draft count made the regime mean_tau and every planning
estimate inf, while a nan tau made _headline_audit's ratio silently pass
(the #302/#338 fail-open class, in the retention gate). Host-only."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import spec_retention_floor_gate as gate


def _rows(**values):
    base = {"regime": "live", "accepted": 2.0}
    base.update(values)
    return [base]


def test_an_infinity_accepted_count_is_refused():
    with pytest.raises(ValueError, match="finite"):
        gate.tau_by_regime([{"regime": "live", "accepted": float("inf")}])


def test_a_nan_accepted_count_is_refused():
    with pytest.raises(ValueError, match="finite"):
        gate.tau_by_regime([{"regime": "live", "accepted": float("nan")}])


def test_the_bare_json_literals_are_refused_at_the_front_door():
    for literal in ('{"regime": "live", "accepted": Infinity}',
                    '{"regime": "live", "accepted": NaN}'):
        with pytest.raises(ValueError, match="finite"):
            gate.tau_by_regime([json.loads(literal)])


def test_finite_evidence_still_scores_exactly():
    rows = [{"regime": "live", "accepted": 1.5}, {"regime": "live", "accepted": 2.5},
            {"regime": "structured", "accepted": 5.0}]
    report = gate.tau_by_regime(rows)
    assert report["regimes"]["live"]["mean_tau"] == 2.0
    assert report["structured_over_live"] == 2.5


def test_the_negatives_and_the_bool_are_still_refused():
    with pytest.raises(ValueError):
        gate.tau_by_regime(_rows(accepted=-1.0))
    with pytest.raises(ValueError):
        gate.tau_by_regime(_rows(accepted=True))
    with pytest.raises(ValueError):
        gate.tau_by_regime(_rows(accepted="3"))


def test_a_speedup_estimate_stays_finite():
    report = gate.tau_report(_rows(accepted=2.0), depth=3, draft_cost=0.3)
    estimate = report["speedup_estimates"]["live"]["estimated_speedup"]
    assert estimate == estimate and 0 < estimate < float("inf")


def test_the_headline_audit_never_sees_a_nan_tau():
    # the shape of the bug: a nan live tau made every comparison False and
    # the audit reported no problem at all; the gate now refuses the row
    with pytest.raises(ValueError, match="finite"):
        gate.tau_report([{"regime": "live", "accepted": float("nan")}],
                        depth=3, draft_cost=0.3)


def test_a_json_int_too_large_for_a_float_is_refused_not_a_crash():
    # json parses a 400-digit accepted count as int; math.isfinite raises
    # OverflowError on it - the refusal must land as ValueError.
    huge = json.loads('{"regime": "live", "accepted": ' + "9" * 400 + "}")
    with pytest.raises(ValueError, match="finite"):
        gate.tau_by_regime([huge])
