"""Production corpus and surgical recipe checks (no downloads or GPU)."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import five_domain_corpus as corpus


DOMAINS = {"inference_engineering", "rl", "sft", "pre_training", "training_post_training"}


def traces(n=2):
    return [corpus.task_and_trace(domain, i)[1] for i in range(n) for domain in corpus.DOMAINS]


def test_generate_verifiable_tasks_and_traces(tmp_path):
    out = tmp_path / "seed"
    assert corpus.main(["generate", "--per-domain", "2", "--out", str(out)]) == 0
    tasks, rows = [
        [json.loads(line) for line in (out / name).read_text().splitlines()]
        for name in ("tasks.jsonl", "traces.jsonl")
    ]
    assert [int(t["answer"]) for t in tasks] == [50331648, 18, 17, 1200000000000000000, 16, 15, -3, 33, 1111, 0]
    assert rows == traces()
    schema = json.loads((Path(__file__).resolve().parents[1] / "specs/five_domain.schema.json").read_text())
    assert set(schema["properties"]["domain"]["enum"]) == DOMAINS
    assert {branch["properties"]["schema"]["const"] for branch in schema["oneOf"]} == {
        tasks[0]["schema"],
        rows[0]["schema"],
    }
    assert len({r["task_id"] for r in tasks}) == len(rows) == 10
    assert {r["domain"] for r in tasks} == DOMAINS
    for task, row in zip(tasks, rows, strict=True):
        assert task["task_id"] == row["task_id"]
        assert task["prompt"].startswith(row["messages"][0]["content"])
        assert row["messages"][-1]["content"].endswith(task["answer"])
        assert row["verified"] is True
    assert corpus.coverage(rows) == dict.fromkeys(DOMAINS, 2)


@pytest.mark.parametrize(
    "field,value",
    [
        ("domain", "other"),
        ("verified", False),
        ("schema", "wrong"),
        ("task_id", "forged"),
        ("messages", []),
        ("index", True),
    ],
)
def test_untrusted_trace_is_reverified(field, value):
    rows = traces()
    rows[0][field] = value
    with pytest.raises(ValueError):
        corpus.coverage(rows)


def test_duplicate_missing_or_skewed_domains_refused():
    rows = traces()
    for bad in ([], rows + rows, rows[:-2], rows + [corpus.task_and_trace("sft", 2)[1]]):
        with pytest.raises(ValueError):
            corpus.coverage(bad)


def test_clean_coverage_at_training_boundary(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus, "MIN_ROWS", 15)
    monkeypatch.setattr(corpus, "MIN_PER_DOMAIN", 2)
    train = tmp_path / "train.jsonl"
    rows = traces()
    replay = [
        dict(
            replay=True,
            replay_source="base-self-generated",
            replay_kind="general",
            messages=[dict(role="user", content=f"Question {i}"), dict(role="assistant", content=f"Answer {i}")],
        )
        for i in range(5)
    ]

    def write(items):
        train.write_text("".join(json.dumps(r) + "\n" for r in items))

    write(rows + replay)
    checked, report = corpus.preflight(train)
    assert checked == rows + replay
    assert report["domains"] == dict.fromkeys(DOMAINS, 2)
    assert report["replay_rows"] == 5
    write(rows + replay + replay[:1])
    with pytest.raises(ValueError, match="hygiene"):
        corpus.preflight(train)
    write(rows + replay[:-1])
    with pytest.raises(ValueError, match="replay"):
        corpus.preflight(train)
    write(rows + [{**replay[0], "task_id": "apl-hld-001"}] + replay[1:])
    with pytest.raises(ValueError, match="contaminated"):
        corpus.preflight(train)
    write(rows + [{**replay[0], "domain": "sft"}] + replay[1:])
    with pytest.raises(ValueError, match="specialist"):
        corpus.preflight(train)
    rows[0]["messages"][-1]["content"] = "wrong"
    write(rows + replay)
    assert corpus.main(["check", "--corpus", str(train)]) == 44
