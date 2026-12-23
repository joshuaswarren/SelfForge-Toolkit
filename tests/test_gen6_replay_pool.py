"""tests/test_gen6_replay_pool.py — fp-data session -> replay pool."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gen6_replay_pool as pool  # noqa: E402


def _user(text):
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def _assistant(text, thinking=None, calls=None):
    blocks = []
    if thinking:
        blocks.append({"type": "thinking", "text": thinking})
    for c in calls or []:
        blocks.append({"type": "toolCall", "name": c[0], "arguments": c[1]})
    if text:
        blocks.append({"type": "text", "text": text})
    return {"role": "assistant", "content": blocks}


def _tool_result(text):
    return {"role": "toolResult",
            "content": [{"type": "text", "text": text}]}


def _write(tmp_path, name, rows):
    p = tmp_path / name
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


class TestConvertMessage:
    def test_toolresult_role_maps_to_tool(self):
        out = pool.convert_message(_tool_result("stdout"))
        assert out == {"role": "tool", "content": "stdout"}

    def test_text_blocks_join(self):
        m = {"role": "assistant",
             "content": [{"type": "text", "text": "a"},
                         {"type": "text", "text": "b"}]}
        assert pool.convert_message(m)["content"] == "a\nb"

    def test_named_toolcall_becomes_tool_calls(self):
        out = pool.convert_message(_assistant("ok", calls=[("run", {"x": 1})]))
        assert out["tool_calls"] == [{"name": "run", "arguments": {"x": 1}}]

    def test_unnamed_toolcall_dropped(self):
        # fp-data exports stub name/arguments — an empty invocation is
        # noise, not a tool contract to teach
        out = pool.convert_message(
            _assistant("ok", calls=[("", "{}")]))
        assert "tool_calls" not in out

    def test_thinking_becomes_reasoning_content(self):
        out = pool.convert_message(_assistant("ok", thinking="hmm"))
        assert out["reasoning_content"] == "hmm"

    def test_unknown_role_dropped(self):
        assert pool.convert_message({"role": "toolResultX",
                                     "content": "t"}) is None


class TestWindowSession:
    def test_ends_on_assistant_answer(self):
        msgs = [pool.convert_message(m) for m in
                [_user("q1"), _assistant("a1"), _user("q2"),
                 _assistant("a2")]]
        rows = pool.window_session(msgs, 40)
        assert len(rows) == 2
        assert all(r[-1]["role"] == "assistant" for r in rows)
        assert rows[0] == msgs[:2] and rows[1] == msgs

    def test_trailing_non_answer_dropped(self):
        msgs = [pool.convert_message(m) for m in
                [_user("q"), _assistant("a"), _tool_result("late")]]
        rows = pool.window_session(msgs, 40)
        assert len(rows) == 1 and len(rows[0]) == 2

    def test_window_cap_tail_slice_opens_on_user(self):
        msgs = [pool.convert_message(m) for m in
                sum(([_user(f"q{i}"), _assistant(f"a{i}")]
                     for i in range(30)), [])]
        rows = pool.window_session(msgs, 10)
        assert len(rows[0]) <= 10
        assert rows[0][0]["role"] == "user"


class TestBuildPool:
    def test_end_to_end(self, tmp_path):
        src = _write(tmp_path, "s.jsonl", [
            {"messages": [_user("q"), _assistant("a")]},
            {"messages": [_user("q"), _assistant("a")]},  # dup session
            {"messages": [_user("q3"), _tool_result("x")]},  # no answer
            {"no_messages": True},
        ])
        out = tmp_path / "pool.jsonl"
        rep = pool.build_pool([src], out)
        assert rep["rows"] == 1
        assert rep["dropped"]["bad_episode"] == 1
        assert rep["dropped"]["malformed_row"] == 1
        r = json.loads(out.read_text().splitlines()[0])
        assert r["messages"][-1]["content"] == "a"

    def test_long_session_capped_and_spread(self, tmp_path):
        src = _write(tmp_path, "s.jsonl", [
            {"messages": sum(([_user(f"q{i}"), _assistant(f"a{i}")]
                             for i in range(30)), [])},
        ])
        out = tmp_path / "pool.jsonl"
        rep = pool.build_pool([src], out, max_rows_per_session=3)
        assert rep["rows"] == 3
        contents = [json.loads(line)["messages"][-1]["content"]
                    for line in out.read_text().splitlines()]
        assert contents == ["a0", "a14", "a29"]  # evenly spread

    def test_pool_rows_pass_dataset_gate(self, tmp_path):
        """The pool the builder's replay_pool() then re-validates."""
        import gen6_dataset as g6
        src = _write(tmp_path, "s.jsonl", [
            {"messages": [_user("q"), _assistant("a")]},
        ])
        p = tmp_path / "pool.jsonl"
        pool.build_pool([src], p)
        rows, notes = g6.replay_pool(p, keep_reasoning=False)
        assert len(rows) == 1 and not notes["dropped"]["malformed"]
