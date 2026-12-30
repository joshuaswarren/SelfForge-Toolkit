from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from shared_verifier_router import Attempt, Case, SharedVerifier, Split, VerificationError, judge_prompt, judge_reply

PRACTICE, REPLICATION, RESERVED = Split.PRACTICE, Split.REPLICATION, Split.RESERVED


def never(_requests):
    pytest.fail("unexpected model judge call")


def test_deterministic_syntax_unit_and_exact_routes_never_load_a_model():
    router = SharedVerifier({PRACTICE: (
        Case("unit", "Execute unit fixture 1", '{"z": [2, true], "a": 0}', "json-unit"),
        Case("syntax", "Format the function", "def f(x):\n    return x * 2", "python-ast"),
        Case("exact", "Which answer token?", "B"),
    )}, fast=never, flagship=never)
    grades = router.grade(PRACTICE, {
        "unit": (Attempt('{"a":0,"z":[2,true]}'), Attempt('{"a":0,"z":[2,1]}'),
                 Attempt('{"a":0,"a":0,"z":[2,true]}'), Attempt('{"a":0}')),
        "syntax": (Attempt("def f(x): return x*2"), Attempt("def f(x): return x+2"), Attempt("def f(")),
        "exact": (Attempt("B"), Attempt("b"), Attempt("B", cut=True)),
    })
    assert grades == {"unit": (True, False, False, False), "syntax": (True, False, False),
                      "exact": (True, False, False)}
    assert router.usage()["practice"] == dict(tier1_answers=10, tier2_groups=0, tier3_groups=0, abstained_answers=0)


def test_replication_uses_fast_tier_and_escalates_only_ambiguous_groups():
    seen_fast, seen_flagship = [], []

    def fast(requests):
        seen_fast.extend(requests)
        return [(True,), (None, True)]

    def flagship(requests):
        seen_flagship.extend(requests)
        return [(True, False)]

    router = SharedVerifier({REPLICATION: (
        Case("unit", "deterministic", "x"),
        Case("cheap", "easy semantic", "limit", "semantic"),
        Case("hard", "tricky semantic", "limit", "semantic"),
    )}, fast=fast, flagship=flagship)
    router.freeze("frozen")
    grades = router.grade(REPLICATION, {
        "unit": (Attempt("x"), Attempt("X")),
        "cheap": (Attempt("threshold"), Attempt("threshold")),
        "hard": (Attempt("tolerance"), Attempt("bound"), Attempt("tolerance")),
    })
    assert grades == {"unit": (True, False), "cheap": (True, True), "hard": (False, True, False)}
    assert [r.question for r in seen_fast] == ["easy semantic", "tricky semantic"]
    assert seen_flagship == seen_fast[1:]
    assert seen_flagship[0].answers == ("bound", "tolerance")
    prompt = judge_prompt(seen_flagship[0])
    assert all(x not in prompt for x in ("placebo", "replication", '"id"', "frozen"))
    assert router.usage()["replication"]["tier3_groups"] == 1


def test_practice_never_uses_flagship_if_fast_abstains():
    seen = []

    def fast(requests):
        seen.extend(requests)
        return [(None,)]

    router = SharedVerifier({PRACTICE: (Case("p", "1+1?", "two", "semantic"),)}, fast=fast, flagship=never)
    assert router.grade(PRACTICE, {"p": (Attempt("2"), Attempt("two"))}) == {"p": (None, True)}
    assert seen[0].answers == ("2",)
    assert router.usage()["practice"]["abstained_answers"] == 1


def test_reserved_bypasses_fast_tier_requires_frozen_candidate_and_exclusive_claim():
    claimed = []

    def judge(requests):
        assert claimed == ["frozen"]
        assert [r.question for r in requests] == ["private question"]
        return [(True,)]

    router = SharedVerifier({PRACTICE: (Case("public", "public question", "same"),),
                             RESERVED: (Case("private", "private question", "same", "semantic"),)},
                            fast=never, flagship=judge)
    answers = {"private": (Attempt("equivalent"), Attempt("same"))}
    with pytest.raises(VerificationError, match="not open"):
        router.grade(RESERVED, answers)
    with pytest.raises(VerificationError, match="does not belong"):
        router.grade(PRACTICE, answers)
    with pytest.raises(VerificationError, match="requires the frozen"):
        router.start_reserved("frozen", claim=lambda: claimed.append("unexpected"))
    router.freeze("frozen")
    with pytest.raises(VerificationError, match="requires the frozen"):
        router.start_reserved("changed", claim=lambda: claimed.append("unexpected"))
    with pytest.raises(VerificationError, match="not open"):
        router.grade(PRACTICE, {"public": (Attempt("same"),)})

    def spent():
        raise FileExistsError("already used")

    with pytest.raises(FileExistsError):
        router.start_reserved("frozen", claim=spent)
    with pytest.raises(VerificationError, match="not open"):
        router.grade(RESERVED, answers)
    router.start_reserved("frozen", claim=lambda: claimed.append("frozen"))
    with pytest.raises(VerificationError, match="not a preview"):
        router.grade(RESERVED, {})
    assert router.grade(RESERVED, answers) == {"private": (True, True)}
    with pytest.raises(VerificationError, match="requires the frozen"):
        router.start_reserved("frozen", claim=spent)
    router.close()
    with pytest.raises(VerificationError, match="not open"):
        router.grade(RESERVED, answers)


@pytest.mark.parametrize("held,diagnostic", [
    (Case("dup", "different question", "b"), "duplicate case ID"),
    (Case("other", "  FULLWIDTH q  ", "b"), "normalized prompt"),
    (Case("other", "different question", "b", group="shared"), "related-task group"),
])
def test_duplicate_ids_normalized_prompts_and_groups_are_rejected(held, diagnostic):
    with pytest.raises(VerificationError, match=diagnostic):
        SharedVerifier({PRACTICE: (Case("DUP", "Ｆｕｌｌｗｉｄｔｈ Q", "a", group="Shared"),),
                        RESERVED: (held,)}, fast=never, flagship=never)


def test_judge_replies_use_strict_labels_and_do_not_reveal_error_payloads():
    assert judge_reply('<think>notes</think>["pass","fail","abstain"]', 3, cut=False) == (True, False, None)
    assert judge_reply('["pass"]', 1, cut=True) == (None,)
    assert judge_reply('[true]', 1, cut=False) == (None,)

    def crash(_requests):
        raise RuntimeError("private model input")

    router = SharedVerifier({RESERVED: (Case("h", "private", "reference", "semantic"),)}, flagship=crash)
    router.freeze("submit")
    router.start_reserved("submit", claim=lambda: None)
    with pytest.raises(VerificationError, match="could not complete a blinded judgement") as raised:
        router.grade(RESERVED, {"h": (Attempt("different"),)})
    assert "private" not in str(raised.value)
