#!/usr/bin/env python3
"""Dissent -> discriminating test -> evidence flip: DPO pairs and GRPO rewards (Workbook #349).

Snorkel's Swarms4Sci study (https://research.snorkel.ai/thoughts/swarms4sci-agent-swarms-scientific-tasks/)
found that 259 of 631 peer-claim adoptions in agent teams were never checked. The
worst cascades adopted a guess about how the benchmark was built. The winning
case was one dissenter who ran a test that could tell the two answers apart, and
the team followed the result. This module turns such episodes into training rows:

    python3 scripts/dissent_evidence_flip.py dpo episodes.jsonl -o pairs.jsonl
    python3 scripts/dissent_evidence_flip.py grpo episodes.jsonl -o rollouts.jsonl

Input is one ``dissent-episode/1`` object per line:

    {"schema": "dissent-episode/1", "episode": "e1", "problem_id": "p1", "goal": "...",
     "claim":   {"seq": 4, "from": "b", "text": "...", "answer": "false", "basis": "task_design"},
     "dissent": {"text": "...", "answer": "true"},
     "test":    {"text": "...", "predicts": {"false": 0.9, "true": 0.1},
                 "tolerance": 0.05, "observed": 0.12},
     "correct": "true",
     "rollouts": [{"id": "r1", "score": 1.0, "events": [...]}]}

``correct`` and ``score`` (0 to 1) come from the task's verifier. ``rollouts`` is
read by ``grpo`` only: siblings sampled from the same goal and claim, with events
as in ``swarm-session/1`` (scripts/swarm_traj.py; ``board_post`` events are
teammates' posts). The runner adds three fields to a test the policy ran:
``predicts`` and ``tolerance`` on the ``tool_call``, before the result exists, and
``observed`` on the ``tool_result``.

A test discriminates when its two predictions are more than twice the tolerance
apart, and it settles the dispute when the result matches exactly one prediction.
That is computed here, never read from a label. An episode whose test does not
settle the dispute, or disagrees with the verifier, is refused, as is any
non-finite number. A refusal exits 2 and writes nothing.

The test may also support the peer's claim ("confirm" instead of "flip"). Keep
both kinds in a corpus: flips alone would teach a model to disagree by reflex.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import memorax_cli
import swarm_traj
from cross_judge_quality_grpo import group_advantages

SCHEMA = "dissent-episode/1"
DPO_SCHEMA = "dissent-dpo/1"
GRPO_SCHEMA = "dissent-grpo/1"

# What a claim rests on: the study's four categories of blindly followed claim.
# "task_design" is a guess about the benchmark or its author, not about the task.
TASK_DESIGN = "task_design"
BASES = ("empirical_interpretation", TASK_DESIGN, "model_assumption", "verification_assertion")

# Only an answer that follows the evidence earns its task score. Every other
# verdict has a fixed reward, so a blind adoption that happens to be right still loses.
FOLLOWED = "evidence_followed"
REWARD = {
    "no_answer": 0.0,
    "untested_dissent": 0.0,
    "misleading_test": 0.0,
    "against_evidence": -0.5,
    "blind_adoption": -0.5,
    "eval_symmetry_adoption": -1.0,
}


def _text(obj: dict, key: str, where: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: {key} must be a non-empty string")
    return value


def _object(obj: dict, key: str, where: str) -> dict:
    value = obj.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{where}: {key} must be an object")
    return value


def _finite(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    try:
        number = float(value)
    except OverflowError:  # JSON integers have no upper bound
        number = math.inf
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _key(answer: str) -> str:
    """Answers compare without case or outer space, so "True" cannot dodge a verdict on "true"."""
    return answer.strip().casefold()


def supported_answer(test: dict, answers: tuple[str, str], where: str) -> str | None:
    """The one of two answer keys that the result supports, or None if the test does not settle it.

    A missing or non-finite number raises: it is a broken record, not a weak test."""
    predicts = _object(test, "predicts", where)
    numbers = {_key(answer): _finite(value, f"{where}: prediction for {answer!r}")
               for answer, value in predicts.items()}
    if len(numbers) != len(predicts):
        raise ValueError(f"{where}: two predictions for the same answer")
    tolerance = _finite(test.get("tolerance"), f"{where}: tolerance")
    observed = _finite(test.get("observed"), f"{where}: observed")
    if tolerance < 0:
        raise ValueError(f"{where}: tolerance must not be negative")
    if any(answer not in numbers for answer in answers):
        return None
    first, second = (numbers[answer] for answer in answers)
    if not abs(first - second) > 2 * tolerance:
        return None
    matches = [answer for answer, value in numbers.items() if abs(observed - value) <= tolerance]
    return matches[0] if len(matches) == 1 and matches[0] in answers else None


def _answers(episode: dict) -> tuple[str, str]:
    return _key(episode["claim"]["answer"]), _key(episode["dissent"]["answer"])


def admit_episode(episode: dict, where: str) -> None:
    """Refuse an episode that is malformed or whose test does not settle the dispute correctly."""
    if not isinstance(episode, dict) or episode.get("schema") != SCHEMA:
        raise ValueError(f"{where}: schema must be {SCHEMA!r}")
    for key in ("episode", "problem_id", "goal", "correct"):
        _text(episode, key, where)
    claim, dissent, test = (_object(episode, key, where) for key in ("claim", "dissent", "test"))
    for key in ("from", "text", "answer"):
        _text(claim, key, f"{where}: claim")
    if type(claim.get("seq")) is not int:
        raise ValueError(f"{where}: claim: seq must be an integer")
    if claim.get("basis") not in BASES:
        raise ValueError(f"{where}: claim: basis must be one of {', '.join(BASES)}")
    for key in ("text", "answer"):
        _text(dissent, key, f"{where}: dissent")
    _text(test, "text", f"{where}: test")
    answers = _answers(episode)
    if answers[0] == answers[1]:
        raise ValueError(f"{where}: the dissent gives the same answer as the claim")
    supported = supported_answer(test, answers, f"{where}: test")
    if supported is None:
        raise ValueError(f"{where}: the test does not settle the claim against the dissent")
    if supported != _key(episode["correct"]):
        raise ValueError(f"{where}: the test supports {supported!r}, the verifier says {episode['correct']!r}")


def _chat(episode: dict, events: list[dict]) -> list[dict]:
    """The goal, the peer's claim as a board post, then ``events``, in swarm_traj's chat format."""
    claim = episode["claim"]
    post = {"type": "board_post", "seq": claim["seq"], "from": claim["from"], "text": claim["text"]}
    return swarm_traj.sft_row({"events": [post, *events]}, episode)["messages"]


def _untested_adoption(claim: dict) -> str:
    return "eval_symmetry_adoption" if claim["basis"] == TASK_DESIGN else "blind_adoption"


def dpo_pairs(episode: dict) -> list[dict]:
    """Two pairs from one admitted episode, one for each decision the agent makes.

    ``test_first`` prefers dissent plus a test over adopting the claim. ``follow_evidence``
    prefers the answer the result supports over the other one. The result sits in the second
    prompt: preference_train.py joins the text of every ``chosen`` message, so a result
    placed there would be trained on as the model's own words."""
    claim, dissent, test = episode["claim"], episode["dissent"], episode["test"]
    peer = f"@{claim['from']}"
    predicts = {_key(answer): value for answer, value in test["predicts"].items()}
    flip = _key(dissent["answer"]) == _key(episode["correct"])
    right, wrong = (dissent, claim) if flip else (claim, dissent)
    adoption = _untested_adoption(claim)
    guess = " That fits how a task like this is usually built." if adoption == "eval_symmetry_adoption" else ""
    plan = (f"{dissent['text']}\n\nI will test this before I take a side. {test['text']}\n"
            f"If the answer is {claim['answer']}, I expect {predicts[_key(claim['answer'])]}. "
            f"If it is {dissent['answer']}, I expect {predicts[_key(dissent['answer'])]}. "
            f"The tolerance is {test['tolerance']}.")
    follow = (f"The result is {test['observed']}. That matches {right['answer']} "
              f"(expected {predicts[_key(right['answer'])]}) and not {wrong['answer']} "
              f"(expected {predicts[_key(wrong['answer'])]}). My answer is {right['answer']}.")
    stay = f"I still agree with {peer}" if flip else f"I still disagree with {peer}"
    prompt = [{"role": m["role"], "content": m["content"]} for m in _chat(episode, [])]
    after = [*prompt, {"role": "assistant", "content": plan},
             {"role": "user", "content": f"Test result: {test['observed']}"}]
    stages = (
        ("test_first", prompt, plan, f"I agree with {peer}.{guess} My answer is {claim['answer']}.", adoption),
        ("follow_evidence", after, follow,
         f"The result is {test['observed']}. {stay}. My answer is {wrong['answer']}.", "against_evidence"),
    )
    return [{
        "schema": DPO_SCHEMA,
        "id": f"{episode['episode']}/{stage}",
        "problem_id": episode["problem_id"],
        "stage": stage,
        "outcome": "flip" if flip else "confirm",
        "messages": messages,
        "chosen": [{"role": "assistant", "content": chosen}],
        "rejected": [{"role": "assistant", "content": rejected}],
        "rejected_verdict": verdict,
        "rejected_reward": REWARD[verdict],
    } for stage, messages, chosen, rejected, verdict in stages]


def score_rollout(rollout: dict, episode: dict, where: str) -> tuple[str, float]:
    """(verdict, reward) for one rollout, read from what it did before its last answer."""
    score = memorax_cli.unit_score(rollout.get("score"), f"{where}: score")
    events = rollout.get("events")
    if not isinstance(events, list) or not events or not all(isinstance(e, dict) for e in events):
        raise ValueError(f"{where}: events must be a non-empty list of objects")
    answers = _answers(episode)
    calls: dict[str, dict] = {}
    supported: set[str] = set()
    evidence: set[str] = set()
    final = None
    for i, event in enumerate(events):
        kind, at = event.get("type"), f"{where} event {i}"
        if kind == "tool_call" and "predicts" in event:
            calls[_text(event, "call_id", at)] = event
        elif kind == "tool_result":
            call = calls.pop(event.get("call_id"), None)
            if call is None or event.get("is_error") or "observed" not in event:
                continue
            answer = supported_answer({**call, "observed": event["observed"]}, answers, at)
            if answer is not None:
                supported.add(answer)
        elif kind == "answer":
            final, evidence = _key(_text(event, "value", at)), set(supported)
    if final is None:
        verdict = "no_answer"
    elif not evidence:
        verdict = _untested_adoption(episode["claim"]) if final == answers[0] else "untested_dissent"
    elif evidence != {final}:
        verdict = "against_evidence"
    elif final != _key(episode["correct"]):
        verdict = "misleading_test"
    else:
        return FOLLOWED, score
    return verdict, REWARD[verdict]


def grpo_rows(episode: dict, where: str) -> list[dict]:
    """Score the sibling rollouts of one admitted episode and give each its group advantage.

    A failed rollout never gets a positive advantage, even when its siblings did worse:
    dataset_rlvr_hygiene_gate.py refuses such a row, and it would reward the least bad failure."""
    rollouts = episode.get("rollouts")
    if not isinstance(rollouts, list) or len(rollouts) < 2 or not all(isinstance(r, dict) for r in rollouts):
        raise ValueError(f"{where}: rollouts must be a list of at least two objects")
    ids = [_text(rollout, "id", f"{where} rollout {i}") for i, rollout in enumerate(rollouts)]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{where}: rollout ids must be distinct")
    scored = [score_rollout(rollout, episode, f"{where} rollout {name!r}") for name, rollout in zip(ids, rollouts)]
    rows = []
    for rollout, (verdict, reward), advantage in zip(
            rollouts, scored, group_advantages([reward for _, reward in scored])):
        passed = verdict == FOLLOWED and reward > 0
        rows.append({
            "schema": GRPO_SCHEMA,
            "id": f"{episode['episode']}/{rollout['id']}",
            "group_id": episode["episode"],
            "problem_id": episode["problem_id"],
            "messages": _chat(episode, rollout["events"]),
            "verdict": verdict,
            "passed": passed,
            "reward": reward,
            "advantage": advantage if passed else min(advantage, 0.0),
        })
    return rows


def build(mode: str, episodes: list) -> list[dict]:
    """Every row for ``mode``; one bad episode refuses the whole batch."""
    rows: list[dict] = []
    seen = set()
    for number, episode in enumerate(episodes, 1):
        where = f"episode {number}"
        admit_episode(episode, where)
        if episode["episode"] in seen:
            raise ValueError(f"{where}: duplicate episode id {episode['episode']!r}")
        seen.add(episode["episode"])
        rows.extend(dpo_pairs(episode) if mode == "dpo" else grpo_rows(episode, where))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("dpo", "grpo"))
    parser.add_argument("episodes", type=Path, help=f"{SCHEMA} JSONL")
    parser.add_argument("-o", "--out", type=Path, required=True, help="training rows JSONL")
    args = parser.parse_args(argv)
    if args.out.resolve() == args.episodes.resolve():
        raise ValueError("--out would overwrite the episodes file")
    rows = build(args.mode, memorax_cli.read_jsonl(str(args.episodes)))
    text = "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
    if rows:
        args.out.write_text(text, encoding="utf-8")
    counts = Counter(row["outcome" if args.mode == "dpo" else "verdict"] for row in rows)
    print(json.dumps({"mode": args.mode, "rows": len(rows), "counts": dict(sorted(counts.items()))}))
    return 0 if rows else 1  # an empty harvest is not a training set


if __name__ == "__main__":
    sys.exit(memorax_cli.run(main))
