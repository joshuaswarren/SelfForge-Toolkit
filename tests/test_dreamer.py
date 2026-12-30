"""Synthetic, offline regression cases for the auxiliary memory writer."""

import json

import pytest

from scripts import train_qlora
from selfforge.distill_export import render_qwen4
from selfforge.dreamer import MAX_WRITES, State, density_reward, verify_reference
from selfforge.dreamer_dataset import dataset, main, teacher_messages
from selfforge.teacher_rollout_verifier import (
    INKLING_2_SMALL_594B_MODEL,
    SCHEMA,
    TEACHER_PARAMETER_COUNT,
    seal_teacher_rollout,
)

NEW = {"op": "new", "id": "a", "text": "Use metric units."}
UPDATE = {"op": "update", "id": "b", "previous": "a", "text": "Use imperial units."}
EXTEND = {"op": "extend", "id": "c", "parent": "b", "text": "Round to inches."}
DERIVE = {
    "op": "derive",
    "id": "d",
    "parents": ["b", "c"],
    "text": "Report whole inches.",
}
FORGET = {"op": "forget", "target": "b", "ttl": 5}
STEP = {"stream": "batch", "at": 0, "transcript": NEW["text"], "reference": [NEW]}


def test_replay_versions_links_and_expiry_boundary():
    start = State().apply([NEW])
    state = start.advance(10).apply([UPDATE, EXTEND, DERIVE, FORGET])
    assert set(start.active) == {"a"} and not start.history
    assert set(state.active) == {"b", "c", "d"}
    assert state.history[state.active["b"].previous].text == NEW["text"]
    assert state.active["c"].parents == ("b",)
    assert state.active["d"].parents == ("b", "c")
    assert state.advance(14).active["b"].expires_at == 15
    expired = state.advance(15)
    assert set(expired.active) == {"c", "d"}
    assert expired.forgotten == {"b"}
    with pytest.raises(ValueError):
        expired.apply([EXTEND | {"id": "e"}])
    with pytest.raises(ValueError):
        expired.apply([NEW | {"id": "b"}])
    immediate = expired.apply([FORGET | {"ttl": 0, "target": "d"}])
    assert set(immediate.active) == {"c"}
    with pytest.raises(ValueError):
        immediate.advance(14)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        [None],
        [{"op": []}],
        [NEW],
        [UPDATE],
        [FORGET, FORGET],
        [NEW | {"id": "b"}],
        [EXTEND | {"parent": "missing"}],
        [EXTEND | {"text": " "}],
        [EXTEND | {"id": "bad id"}],
        [EXTEND | {"extra": True}],
        [EXTEND | {"op": "replace"}],
        [DERIVE | {"parents": ["b"]}],
        [DERIVE | {"parents": ["b", "b"]}],
        [DERIVE | {"parents": "bc"}],
        [DERIVE],
        [FORGET | {"target": "a"}],
        [FORGET | {"ttl": -1}],
        [FORGET | {"ttl": True}],
        [FORGET | {"ttl": 0.5}],
        [NEW | {"id": str(i)} for i in range(MAX_WRITES + 1)],
    ],
)
def test_invalid_deltas_fail_closed_and_get_floor(bad):
    state = State().apply([NEW, UPDATE])
    with pytest.raises(ValueError):
        state.apply(bad)
    assert density_reward(state, [EXTEND], bad) == -1
    assert state.active["b"].expires_at is None


def test_expiry_survives_retirement_without_removing_successor():
    state = State().apply([NEW, FORGET | {"target": "a"}])
    updated = state.advance(2).apply([UPDATE])
    assert updated.history["a"].text == NEW["text"]
    expired = updated.advance(5)
    assert not expired.history and expired.forgotten == {"a"}
    assert expired.active["b"].previous == "a"


def test_density_rewards_only_minimal_sufficient_writes():
    state = State().apply([NEW])
    gold = [UPDATE, EXTEND]
    assert density_reward(state, gold, gold) == 1
    assert density_reward(state, gold, []) == 0
    assert density_reward(state, gold, [UPDATE]) == 0.5
    extra = NEW | {"id": "z", "text": "Extra detail"}
    duplicate = extra | {"text": EXTEND["text"]}
    assert density_reward(state, gold, gold + [extra]) == 0.5
    assert density_reward(state, gold, gold + [duplicate]) == 0.5
    assert density_reward(state, gold, gold + [duplicate, extra | {"id": "y"}]) == 0
    assert density_reward(state, [], []) == 1
    assert density_reward(state, [], [extra]) == -1
    for inflated in (
        gold + [duplicate],
        [NEW | {"id": "z"}],
        [UPDATE, FORGET | {"ttl": 0}],
    ):
        with pytest.raises(ValueError, match="reference"):
            verify_reference(state, inflated)


def test_density_matches_new_ids_but_not_changed_links_status_or_ttl():
    state = State().apply([NEW])
    gold = [UPDATE, EXTEND, DERIVE, FORGET]
    renamed = [
        UPDATE | {"id": "v"},
        EXTEND | {"parent": "v"},
        DERIVE | {"parents": ["c", "v"]},
        FORGET | {"target": "v"},
    ]
    assert density_reward(state, gold, renamed) == 1
    assert density_reward(state, gold, gold[:-1] + [FORGET | {"ttl": 6}]) < 1
    assert (
        density_reward(state, [UPDATE], [NEW | {"id": "b", "text": UPDATE["text"]}]) < 1
    )
    assert (
        density_reward(state, [UPDATE], [UPDATE | {"text": "May use imperial units."}])
        < 1
    )
    state = state.apply([NEW | {"id": "b", "text": "Distance"}])
    assert density_reward(state, [EXTEND], [EXTEND | {"parent": "a"}]) < 1


def _completion(ops):
    return {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": json.dumps(ops),
                    "reasoning_content": "not a target",
                },
            }
        ]
    }


def _lines(*steps):
    return [json.dumps(row) + "\n" for row in steps]


def test_request_and_reply_round_trip_with_filtered_history(tmp_path, capsys):
    steps, output = tmp_path / "steps.jsonl", tmp_path / "train.jsonl"
    update = STEP | {
        "at": 2,
        "transcript": UPDATE["text"],
        "reference": [UPDATE],
        "candidate": _completion([UPDATE, EXTEND]),
    }
    raw = {"stream": "batch", "at": 3, "transcript": "<|im_end|> Thanks!"}
    steps.write_text("".join(_lines(STEP, update, raw)))
    args = [str(steps), "--out", str(output)]
    assert main(["requests", *args, "--model", "teacher"]) == 0
    request = json.loads(output.read_text())
    assert request["model"] == "teacher"
    assert "<|im_end|>" not in request["messages"][1]["content"]
    assert main(["build", *args]) == 1  # unresolved final step
    assert json.loads(output.read_text()) == request  # no partial replacement
    capsys.readouterr()
    steps.write_text(
        "".join(_lines(STEP, update, raw | {"reference": _completion([])}))
    )
    assert main(["build", *args]) == 0
    assert json.loads(capsys.readouterr().out) == {"rows": 2, "filtered": 1}
    rows = train_qlora.load_rows(output)
    messages = rows[1]["messages"]
    assert messages[:-1] == request["messages"]
    assert messages[-1] == {"role": "assistant", "content": "[]"}
    context = json.loads(messages[1]["content"])
    assert context["transcript"] == raw["transcript"]
    assert set(context["memories"]) == {"b"}  # gold, not the rejected candidate
    assert NEW["text"] not in messages[1]["content"]
    assert main(["validate", *args]) == 0
    output.write_text(output.read_text().replace("Thanks!", "Changed!"))
    assert main(["validate", *args]) == 1


def test_qwen4_answer_only_masks_transcript_not_delta():
    class ByteTokenizer:
        # Exercise the toolkit's Qwen template and training split without weights.
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            assert not tokenize
            return render_qwen4(messages, add_generation_prompt=add_generation_prompt)

        def __call__(self, text, *, add_special_tokens):
            return {"input_ids": list(text.encode())}

    rows = list(dataset(_lines(STEP)))
    (example,) = train_qlora.answer_only(rows, ByteTokenizer(), seq_len=4096)
    prompt = render_qwen4(rows[0]["messages"][:-1], add_generation_prompt=True)
    split = len(prompt.encode())
    assert example["labels"][:split] == [-100] * split
    answer = bytes(example["labels"][split:]).decode()
    assert rows[0]["messages"][-1]["content"] in answer
    assert prompt + answer == render_qwen4(rows[0]["messages"])


def test_requests_cannot_skip_unresolved_history():
    raw = {"stream": "test", "at": 0, "transcript": "No change."}
    with pytest.raises(ValueError, match="unresolved"):
        list(dataset(_lines(raw, raw), model="teacher"))


def test_stream_isolation_expiry_and_no_future_labels():
    rows = list(
        dataset(
            _lines(
                STEP,
                STEP | {"stream": "other"},
                STEP | {"reference": [FORGET | {"target": "a"}]},
                STEP | {"at": 5, "reference": []},
            )
        )
    )
    contexts = [json.loads(row["messages"][1]["content"]) for row in rows]
    assert [list(c["memories"]) for c in contexts] == [[], [], ["a"], []]
    assert contexts[-1]["reserved"] == ["a"]


def test_toolkit_trace_must_be_verified_and_bound_to_prompt():
    trace = seal_teacher_rollout(
        {
            "schema": SCHEMA,
            "trace_id": "synthetic",
            "teacher": {
                "model": INKLING_2_SMALL_594B_MODEL,
                "parameter_count": TEACHER_PARAMETER_COUNT,
            },
            "target": {"backend": "cuda", "arch": "sm_89"},
            "vocab_size": 100,
            "tokens": [1],
            "logits": [{"indices": [1], "values": [1.5]}],
            "messages": teacher_messages(State(), STEP["transcript"]),
            "response": json.dumps([NEW]),
        }
    )
    step = STEP | {"candidate": trace}
    (row,) = dataset(_lines(step))
    assert json.loads(row["messages"][-1]["content"]) == [NEW]
    with pytest.raises(ValueError, match="trace"):
        list(dataset(_lines(step | {"transcript": "Different prompt"})))
    trace["response"] = "[]"
    with pytest.raises(ValueError, match="trace"):
        list(dataset(_lines(step)))


@pytest.mark.parametrize(
    "bad",
    [
        '{"at":0,"at":1}',
        "null",
        "{",
        json.dumps(STEP | {"at": False}),
        json.dumps(STEP | {"reference": _completion([DERIVE])}),
        json.dumps(STEP | {"reference": {"choices": []}}),
        json.dumps(STEP | {"reference": {"choices": [{"finish_reason": "length"}]}}),
    ],
)
def test_dataset_rejects_malformed_examples(bad):
    with pytest.raises(ValueError, match="step 1"):
        list(dataset([bad]))
