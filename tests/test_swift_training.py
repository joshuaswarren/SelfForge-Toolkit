import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import swift_training as swift

TASK = {"task_id": "sum", "split": "train", "prompt_ids": [11, 12], "gold": [13, 14]}
BLOCK = [1, 2, 3, 4]
SHORT = {"thinking_ids": BLOCK, "answer_ids": [13, 14]}
LONG = {"thinking_ids": BLOCK * 3, "answer_ids": [13, 14]}
WRONG = {"thinking_ids": [1], "answer_ids": [8], "verified": True}


def verify(task, answer_ids):
    return answer_ids == task["gold"]


def test_only_verified_solutions_set_the_efficient_prefix():
    group = swift.verified_group(TASK, [WRONG, LONG, SHORT], verify)
    assert group == [(LONG, [4, 8]), (SHORT, [])]
    assert swift.verified_group(TASK, [WRONG, LONG], verify) == [(LONG, [])]
    assert swift.verified_group(TASK, [WRONG], verify) == []
    novel = dict(SHORT, thinking_ids=list(range(16)))
    assert swift.verified_group(TASK, [SHORT, novel], verify)[1] == (novel, [])


def test_repeat_after_a_gap_but_not_overlapping_or_inside_protected_prefix():
    prefix = dict(SHORT, thinking_ids=[0] * 8)
    repeat = dict(LONG, thinking_ids=BLOCK * 2 + [9, 10] + BLOCK)
    assert swift.verified_group(TASK, [prefix, repeat], verify)[1][1] == [10]
    overlap = dict(LONG, thinking_ids=[7, 8, 9, 9, 9, 9, 9])
    assert swift.verified_group(TASK, [SHORT, overlap], verify)[1][1] == []


def test_entropy_filter_spares_confident_repetitions():
    logits = torch.tensor([[20., 0., 0.], [0., 0., 0.]], requires_grad=True)
    assert swift.loop_mask(logits).tolist() == [False, True]
    with pytest.raises(ValueError, match="finite"):
        swift.loop_mask(torch.tensor([[0., float('nan')]]))


@pytest.mark.parametrize("task,rows,grader", [
    (dict(TASK, split="heldout"), [SHORT], verify),
    (dict(TASK, prompt_ids=[]), [SHORT], verify),
    (TASK, [dict(SHORT, answer_ids=[])], verify),
    (TASK, [dict(SHORT, thinking_ids=[True])], verify),
    (TASK, [SHORT], lambda *_: "false"),
])
def test_mining_refuses_bad_evidence(task, rows, grader):
    with pytest.raises(ValueError):
        swift.verified_group(task, rows, grader)
