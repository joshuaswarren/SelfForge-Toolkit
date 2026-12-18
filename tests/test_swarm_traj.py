"""Tests for scripts/swarm_traj.py: SmolSwarm capture/filter for Gen-5/6."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import swarm_traj as st


def _member(mid, events=None, correct=True, final="42", posts=None):
    return {"id": mid, "role": "worker", "final_answer": final,
            "correct": correct, "events": events or []}


def _session(members, board=None, team_correct=True, **kw):
    return {"schema": st.SCHEMA, "session": "s1", "problem_id": "p1",
            "goal": "solve it", "team_correct": team_correct,
            "board": board or [], "members": members, **kw}


def _good_member(mid, posts_seq=1, correct=True):
    """A member who worked, saw a teammate's post, verified, shared."""
    return _member(mid, correct=correct, events=[
        {"type": "assistant", "text": "my approach"},
        {"type": "tool_call", "tool": "python", "args": "x=1", "call_id": "c1"},
        {"type": "tool_result", "tool": "python", "call_id": "c1", "text": "1"},
        {"type": "board_post", "seq": posts_seq, "from": "other", "text": "got 42?"},
        {"type": "tool_call", "tool": "python", "args": "x=2", "call_id": "c2"},
        {"type": "tool_result", "tool": "python", "call_id": "c2", "text": "42"},
        {"type": "assistant", "text": "verified, 42"},
        {"type": "answer", "value": "42"},
    ])


GOOD_BOARD = [
    {"seq": 1, "ts": 1.0, "from": "a", "to": ["b"], "kind": "message",
     "text": "@b my answer is 42", "ref": 0},
    {"seq": 2, "ts": 2.0, "from": "b", "to": [], "kind": "message",
     "text": "checked mine too: 42", "ref": 1},
]


# ---------------- board_stats ----------------

def test_stats_count_posts_mentions_replies():
    s = _session([_member("a"), _member("b")], board=GOOD_BOARD)
    d = st.board_stats(s)
    assert d["posts"] == 2 and d["silent_members"] == 0 and not d["silent_team"]
    assert d["mentions"] == 1 and d["reply_rate"] == 1.0


def test_stats_silent_team_and_members():
    s = _session([_member("a"), _member("b"), _member("c")],
                 board=[{"seq": 1, "from": "a", "to": [], "kind": "message", "text": "hi"}])
    d = st.board_stats(s)
    assert d["silent_members"] == 2 and not d["silent_team"]
    assert st.board_stats(_session([_member("a")]))["silent_team"]


def test_stats_coordination_share():
    m = _member("a", events=[
        {"type": "tool_call", "tool": "post_message", "args": "hi", "call_id": "c1"},
        {"type": "tool_result", "tool": "post_message", "call_id": "c1", "text": "ok"},
        {"type": "tool_call", "tool": "python", "args": "1", "call_id": "c2"},
        {"type": "tool_result", "tool": "python", "call_id": "c2", "text": "1"},
    ])
    assert st.board_stats(_session([m]))["coordination_share"] == 0.5


def test_stats_ignores_system_posts():
    s = _session([_member("a")], board=[
        {"seq": 1, "from": "system", "to": [], "kind": "system", "text": "run ended"}])
    assert st.board_stats(s)["posts"] == 0


# ---------------- collaboration axis ----------------

def test_shared_answer_requires_own_post_with_the_answer():
    m = _member("a")
    s = _session([m], board=[{"seq": 1, "from": "a", "to": [], "kind": "message",
                              "text": "still working on it"}])
    assert not st._shared_answer(m, s)
    s["board"].append({"seq": 2, "from": "a", "to": [], "kind": "message",
                       "text": "final: 42"})
    assert st._shared_answer(m, s)


def test_team_interactions_counts_reply_mention_revision():
    members = [_member("a", events=[
        {"type": "board_post", "seq": 1, "from": "b", "text": "got 41"},
        {"type": "answer", "value": "41"},   # first answer
        {"type": "answer", "value": "42"},   # revision after the post
    ]), _member("b")]
    s = _session(members, board=[
        {"seq": 1, "from": "b", "to": ["a"], "kind": "message", "text": "@a got 41"},
        {"seq": 2, "from": "a", "to": [], "kind": "message", "text": "re", "ref": 1},
    ])
    assert st.team_interactions(s) == 3  # mention + reply + revision
    assert st.team_interactions(_session([_member("a")])) == 0


# ---------------- quality axis ----------------

def test_unmatched_and_errored_tool_calls():
    m = _member("a", events=[
        {"type": "tool_call", "tool": "python", "args": "1", "call_id": "c1"}])
    assert "unmatched tool call" in st.quality_problems(m, _session([m]))
    m2 = _member("a", events=[
        {"type": "tool_call", "tool": "python", "args": "1", "call_id": "c1"},
        {"type": "tool_result", "tool": "python", "call_id": "c1",
         "text": "boom", "is_error": True}])
    assert "errored tool call" in st.quality_problems(m2, _session([m2]))


def test_repetitive_tool_loop():
    ev = []
    for i in range(3):
        ev += [{"type": "tool_call", "tool": "python", "args": "same", "call_id": f"c{i}"},
               {"type": "tool_result", "tool": "python", "call_id": f"c{i}", "text": "x"}]
    assert "repetitive tool loop" in st.quality_problems(_member("a", ev), _session([]))
    # Two identical calls separated by different work is not a loop.
    ev2 = ev[:4] + [{"type": "tool_call", "tool": "python", "args": "other", "call_id": "c9"},
                    {"type": "tool_result", "tool": "python", "call_id": "c9", "text": "x"}]
    assert "repetitive tool loop" not in st.quality_problems(_member("a", ev2), _session([]))


def test_empty_agreement_but_verified_agreement_is_fine():
    agree = [{"type": "board_post", "seq": 1, "from": "b", "text": "it is 42"},
             {"type": "assistant", "text": "you're right, same answer"}]
    assert "empty agreement" in st.quality_problems(_member("a", agree), _session([]))
    verified = [{"type": "board_post", "seq": 1, "from": "b", "text": "it is 42"},
                {"type": "tool_call", "tool": "python", "args": "check", "call_id": "c1"},
                {"type": "tool_result", "tool": "python", "call_id": "c1", "text": "42"},
                {"type": "assistant", "text": "you're right, same answer"}]
    assert "empty agreement" not in st.quality_problems(_member("a", verified), _session([]))


def test_unverified_answer_change_but_verified_is_fine():
    blind = [{"type": "answer", "value": "41"},
             {"type": "board_post", "seq": 1, "from": "b", "text": "it is 42"},
             {"type": "answer", "value": "42"}]
    assert "unverified answer change" in st.quality_problems(_member("a", blind), _session([]))
    checked = [{"type": "answer", "value": "41"},
               {"type": "board_post", "seq": 1, "from": "b", "text": "it is 42"},
               {"type": "tool_call", "tool": "python", "args": "verify", "call_id": "c1"},
               {"type": "tool_result", "tool": "python", "call_id": "c1", "text": "42"},
               {"type": "answer", "value": "42"}]
    assert not st.quality_problems(_member("a", checked), _session([]))


def test_over_context_window():
    m = _member("a", events=[{"type": "assistant", "text": "x"}])
    m["context_tokens"] = 200000
    s = _session([m], context_window=131072)
    assert "over context window" in st.quality_problems(m, s)


# ---------------- verdict ----------------

def test_good_member_keeps():
    s = _session([_good_member("a"), _good_member("b")], board=GOOD_BOARD)
    assert st.trajectory_verdict(s["members"][0], s)["keep"]


def test_verdict_reasons_name_each_axis():
    silent = _member("a")  # correct but never posted, no events
    s = _session([silent, _member("b")], board=[])
    v = st.trajectory_verdict(silent, s)
    assert not v["keep"]
    assert "answer never shared on board" in v["reasons"]
    assert "no team interaction" in v["reasons"]


def test_incorrect_agent_or_team_drops_even_great_collaboration():
    m = _good_member("a", correct=False)
    s = _session([m], board=GOOD_BOARD)
    assert "agent not verified correct" in st.trajectory_verdict(m, s)["reasons"]
    s2 = _session([_good_member("a")], board=GOOD_BOARD, team_correct=False)
    assert "team not verified correct" in st.trajectory_verdict(s2["members"][0], s2)["reasons"]


# ---------------- sft_row ----------------

def test_sft_row_masks_loss_to_own_turns():
    s = _session([_good_member("a")])
    row = st.sft_row(s["members"][0], s)
    assert row["schema"] == st.OUT_SCHEMA and row["member"] == "a"
    by_role = {}
    for msg in row["messages"]:
        by_role.setdefault(msg["role"], []).append(msg["loss"])
    assert all(x == 0 for x in by_role["user"])       # goal + delivered posts
    assert all(x == 1 for x in by_role["assistant"])  # own turns train
    assert by_role["tool"] == [0, 0]                  # tool results don't
    posts = [m for m in row["messages"] if m["content"] and "board #" in str(m["content"])]
    assert posts and all(p["loss"] == 0 and p["role"] == "user" for p in posts)


def test_sft_row_tool_call_shape_matches_gen5_corpus():
    s = _session([_good_member("a")])
    row = st.sft_row(s["members"][0], s)
    call = next(m for m in row["messages"] if m.get("tool_calls"))
    assert call["role"] == "assistant" and call["content"] is None
    assert call["tool_calls"][0]["name"] == "python"


# ---------------- build ----------------

def test_build_writes_kept_rows_and_counts_drops(tmp_path):
    good = _session([_good_member("a"), _good_member("b")], board=GOOD_BOARD)
    silent = _session([_member("x"), _member("y")], board=[], problem_id="p2")
    f = tmp_path / "sessions.jsonl"
    f.write_text(json.dumps(good) + "\n" + json.dumps(silent) + "\n")
    report = st.build(f, tmp_path / "out")
    assert report["sessions"] == 2 and report["kept"] == 2
    assert report["member_trajectories"] == 4
    assert report["drop_reasons"]["answer never shared on board"] == 2
    rows = [json.loads(line) for line in (tmp_path / "out" / "swarm_train.jsonl").read_text().splitlines()]
    assert {r["member"] for r in rows} == {"a", "b"}


def test_read_sessions_rejects_other_schemas(tmp_path):
    f = tmp_path / "s.jsonl"
    f.write_text(json.dumps({"schema": "something-else/9"}) + "\n")
    with pytest.raises(ValueError, match="schema"):
        st.read_sessions(f)
