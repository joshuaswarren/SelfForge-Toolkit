"""Zero-contamination trace loader: every kind loads, and anything the training set also holds is refused.

Run: python3 -m pytest tests/test_clean_trace_loader.py
"""
from __future__ import annotations

import hashlib
import json
import random
import string
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import clean_trace_loader as loader  # noqa: E402


def words(seed, n=30):
    rng = random.Random(seed)
    return " ".join("".join(rng.choices(string.ascii_lowercase, k=6)) for _ in range(n))


def kernel(**changes):
    return {"schema": "selfforge-rsi3-verified-trace/6", "trace_id": "k-1", "task_id": "k-1", "verified": True,
            "optimized_code": "def forward(x):\n    return x * 2\n", "baseline_code": "def forward(x):\n    return 2 * x\n",
            **changes}


def apple_kernel():
    return {"schema": "selfforge-apple-rsi3-trace/1", "trace_id": "k-2", "task_id": "k-2", "verdict": "pass",
            "candidate_source": "kernel void main() {}"}


def inference(**changes):
    return {"schema": "lxe-inference-technique-pair/1", "id": "i-1", "prompt": words(1), "response": words(2), **changes}


def rsi(**changes):
    return {"trace_id": "r-1", "task_id": "r-1", "prompt": words(3), "source": "def forward(x):\n    return x\n",
            "proposer_model": "M", "verdict": "pass", **changes}


def jsonl(path: Path, rows) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def remnic(root: Path, records: dict[str, str], tamper: dict[str, str] | None = None) -> Path:
    """A Remnic `export --format json` directory whose manifest lists every record."""
    root.mkdir()
    files = [{"path": p, "sha256": hashlib.sha256(t.encode()).hexdigest(), "bytes": len(t.encode())} for p, t in records.items()]
    manifest = {"format": "openclaw-engram-export", "schemaVersion": 1, "files": files}
    (root / "manifest.json").write_text(json.dumps(manifest))
    records_out = [{"path": p, "content": (tamper or {}).get(p, t)} for p, t in records.items()]
    (root / "bundle.json").write_text(json.dumps({"manifest": manifest, "records": records_out}))
    return root


def run(tmp_path: Path, kinds: dict, train_rows: list, capsys) -> tuple[int, dict]:
    """(exit code, receipt) of a run over kind -> rows, against train_rows."""
    tmp_path.mkdir(exist_ok=True)
    argv = ["--train", str(jsonl(tmp_path / "train.jsonl", train_rows))]
    for kind, rows in kinds.items():
        path = remnic(tmp_path / "memory", rows) if kind == "remnic" else jsonl(tmp_path / f"{kind}.jsonl", rows)
        argv += [f"--{kind}", str(path)]
    code = loader.main(argv)
    return code, json.loads(capsys.readouterr().out)


def test_every_kind_loads_clean_against_the_training_set(tmp_path, capsys):
    train_rows = [{"messages": [{"role": "user", "content": words(5)}, {"role": "assistant", "content": words(6)}]},
                  {"prompt": words(7), "response": words(8), "task_id": "train-task"}]
    code, report = run(tmp_path, {"kernel": [kernel(), apple_kernel()], "inference": [inference()], "rsi": [rsi()],
                                  "remnic": {"facts/a.md": words(4)}}, train_rows, capsys)
    assert code == 0 and report["ok"] is True and report["overlapping"] == 0 and report["read"] == 5
    assert {kind: v["rows"] for kind, v in report["kinds"].items()} == {
        "kernel": 2, "inference": 1, "rsi": 1, "remnic": 1}
    assert report["train"]["rows"] == 2
    assert report["train"]["files"][str(tmp_path / "train.jsonl")] == hashlib.sha256(
        (tmp_path / "train.jsonl").read_bytes()).hexdigest()
    assert len(report["train"]["sha256"]) == 64


@pytest.mark.parametrize("kind, leak, ids", [
    ("kernel", lambda text: [kernel(optimized_code=text)], ["k-1"]),
    ("inference", lambda text: [inference(response=text)], ["i-1"]),
    ("rsi", lambda text: [rsi(source=text)], ["r-1"]),
    ("remnic", lambda text: {"facts/a.md": text}, ["facts/a.md"]),
])
def test_training_text_inside_any_kind_is_contamination(tmp_path, capsys, kind, leak, ids):
    leaked = words(9, 40)
    code, report = run(tmp_path, {kind: leak(leaked)}, [{"prompt": "Explain", "response": leaked}], capsys)
    assert code == 1 and report["ok"] is False and report["overlapping"] == 1
    [hit] = report["kinds"][kind]["overlaps"]
    assert hit["line"] == 1 and hit["ids"] == ids
    assert hit["shared"] == 29  # the whole document and its 28 thirteen-word windows


def test_a_shared_window_is_thirteen_words(tmp_path, capsys):
    shared = words(10, 13)
    code, _ = run(tmp_path, {"inference": [inference(response=f"{shared} {words(11)}")]},
                  [{"response": f"{shared} {words(12)}"}], capsys)
    assert code == 1
    twelve = " ".join(shared.split()[:12])
    code, report = run(tmp_path / "short", {"inference": [inference(response=f"{twelve} {words(11)}")]},
                       [{"response": f"{twelve} {words(12)}"}], capsys)
    assert code == 0 and report["ok"] is True


def test_a_shared_task_id_is_contamination_even_when_the_text_differs(tmp_path, capsys):
    code, report = run(tmp_path, {"rsi": [rsi()]},
                       [{"task_id": "R-1", "prompt": words(20), "response": words(21)}], capsys)
    assert code == 1
    [hit] = report["kinds"]["rsi"]["overlaps"]
    assert hit["shared"] == 1 and hit["ids"] == ["r-1"]


def test_a_leak_in_a_field_the_hygiene_gate_does_not_name_is_still_a_leak(tmp_path, capsys):
    leaked = words(12, 40)
    trace_side = ({"prompt": words(1), "response": words(2), "answer": leaked}, {"answer": leaked})
    train_side = ({"prompt": words(3), "response": leaked}, {"prompt": words(4), "response": words(5), "answer": leaked})
    for trace, trained in (trace_side, train_side):
        code, report = run(tmp_path, {"inference": [trace]}, [trained], capsys)
        [hit] = report["kinds"]["inference"]["overlaps"]
        assert code == 1 and hit["shared"] == 29


def test_short_unlisted_values_are_labels_not_text(tmp_path, capsys):
    meta = {"verdict": "pass", "split": "train", "proposer_quant": "Q4_K_M", "turn": 1, "family": "scale_add"}
    trained = rsi(task_id="other", prompt=words(40), source=words(41), **meta)
    code, report = run(tmp_path, {"rsi": [rsi(**meta)]}, [trained], capsys)
    assert code == 0 and report["ok"] is True


def test_a_fullwidth_copy_of_the_training_text_is_the_same_text(tmp_path, capsys):
    leaked = words(13, 40)
    fullwidth = leaked.translate(str.maketrans("abcdefghij", "ａｂｃｄｅｆｇｈｉｊ"))
    assert fullwidth != leaked
    code, _ = run(tmp_path, {"inference": [inference(response=fullwidth)]}, [{"response": leaked}], capsys)
    assert code == 1


def test_training_directories_are_read_recursively(tmp_path, capsys):
    corpus = tmp_path / "corpus"
    (corpus / "sub").mkdir(parents=True)
    leaked = words(14, 40)
    jsonl(corpus / "top.jsonl", [{"prompt": words(15), "response": words(16)}])
    jsonl(corpus / "sub" / "leak.jsonl", [{"text": leaked}])
    code = loader.main(["--inference", str(jsonl(tmp_path / "inference.jsonl", [inference(response=leaked)])),
                        "--train", str(corpus)])
    report = json.loads(capsys.readouterr().out)
    assert code == 1 and len(report["train"]["files"]) == 2


def test_normalized_text_matches_across_case_and_whitespace(tmp_path, capsys):
    text = words(22)
    code, _ = run(tmp_path, {"inference": [inference(response=text.upper().replace(" ", "\n   "))]},
                  [{"response": text}], capsys)
    assert code == 1


@pytest.mark.parametrize("kind, row, message", [
    ("kernel", kernel(verified=False), "not verified"),
    ("kernel", {"schema": "selfforge-apple-rsi3-trace/1", "verdict": "fail", "candidate_source": "x"}, "not verified"),
    ("rsi", {"trace_id": "r-1", "source": "x"}, "rsi trace has no prompt"),
    ("inference", {"id": "i-1", "prompt": "x"}, "inference trace has no response"),
])
def test_a_row_without_its_kinds_shape_is_refused(tmp_path, capsys, kind, row, message):
    code, report = run(tmp_path, {kind: [row]}, [{"prompt": words(30), "response": words(31)}], capsys)
    assert code == 2 and message in report["refused"] and report["ok"] is False


def test_a_kernel_row_of_another_schema_is_refused(tmp_path, capsys):
    code, report = run(tmp_path, {"kernel": [{"schema": "selfforge-rsi3-baseline-grade/1", "task_id": "k-9", "verified": True}]},
                       [{"prompt": words(17), "response": words(18)}], capsys)
    assert code == 2 and "not a verified trace schema" in report["refused"]


def test_a_line_that_is_not_json_is_refused(tmp_path, capsys):
    (tmp_path / "inference.jsonl").write_text("{not json}\n")
    code = loader.main(["--inference", str(tmp_path / "inference.jsonl"),
                        "--train", str(jsonl(tmp_path / "train.jsonl", [inference()]))])
    report = json.loads(capsys.readouterr().out)
    assert code == 2 and "inference.jsonl:1" in report["refused"]


def test_a_json_string_may_hold_a_raw_line_separator(tmp_path, capsys):
    row = inference(prompt="first\u2028second")
    path = tmp_path / "inference.jsonl"
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    code = loader.main(["--inference", str(path), "--train", str(jsonl(tmp_path / "train.jsonl", [row]))])
    report = json.loads(capsys.readouterr().out)
    assert code == 1 and report["kinds"]["inference"]["rows"] == 1


def test_a_file_that_is_not_utf8_is_refused(tmp_path, capsys):
    (tmp_path / "inference.jsonl").write_bytes(b'{"prompt": "\xff\xfe"}\n')
    code = loader.main(["--inference", str(tmp_path / "inference.jsonl"),
                        "--train", str(jsonl(tmp_path / "train.jsonl", [inference()]))])
    report = json.loads(capsys.readouterr().out)
    assert code == 2 and "refused" in report


def test_a_remnic_record_that_fails_its_manifest_is_refused(tmp_path, capsys):
    root = remnic(tmp_path / "memory", {"facts/a.md": words(4)}, tamper={"facts/a.md": words(5)})
    code = loader.main(["--remnic", str(root),
                        "--train", str(jsonl(tmp_path / "train.jsonl", [inference(prompt=words(6), response=words(7))]))])
    report = json.loads(capsys.readouterr().out)
    assert code == 2 and "does not match its SHA-256 or size" in report["refused"]


def test_an_empty_training_set_is_refused(tmp_path, capsys):
    code, report = run(tmp_path, {"inference": [inference()]}, [], capsys)
    assert code == 2 and "training set" in report["refused"] and "would pass every trace" in report["refused"]


def test_a_kind_with_no_rows_is_refused(tmp_path, capsys):
    code, report = run(tmp_path, {"inference": [], "rsi": [rsi()]}, [inference()], capsys)
    assert code == 2 and "no inference traces" in report["refused"]


def test_a_directory_of_training_files_is_read(tmp_path, capsys):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    leaked = words(33, 40)
    jsonl(corpus / "a.jsonl", [{"prompt": words(34), "response": words(35)}])
    jsonl(corpus / "b.jsonl", [{"text": leaked}])
    code = loader.main(["--inference", str(jsonl(tmp_path / "inference.jsonl", [inference(response=leaked)])),
                        "--train", str(corpus)])
    report = json.loads(capsys.readouterr().out)
    assert code == 1 and report["train"]["rows"] == 2 and len(report["train"]["files"]) == 2
