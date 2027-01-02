"""Goal G45: the frozen held-out math benchmark and its mutation-proof loader.

Two things are under test: the shipped fixture (50+ tasks with a statement and
an expected result, all of them correct) and the loader's refusal to let the
benchmark move -- on disk, in memory, or through the grader.

Run: python3 -m pytest tests/test_heldout_math.py
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "scripts"))
import heldout_math as hm  # noqa: E402

ROOT = Path(__file__).absolute().parents[1]
SCRIPT = ROOT / "scripts" / "heldout_math.py"
FIXTURE = ROOT / "data" / "heldout_math_tasks.json"


def _doc() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _write(tmp_path: Path, doc: dict) -> Path:
    p = tmp_path / "heldout_math_tasks.json"
    p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# The fixture: 50+ tasks, statement + expected result, every answer correct
# ---------------------------------------------------------------------------

def test_fixture_ships_at_least_50_held_out_tasks():
    doc = _doc()
    assert doc["schema"] == hm.SCHEMA
    assert doc["version"] == hm.VERSION
    assert doc["split"] == hm.SPLIT
    assert len(doc["tasks"]) >= hm.MIN_TASKS
    suite = hm.load_heldout_math()
    assert len(suite) == len(doc["tasks"]) >= 50


def test_every_task_has_a_statement_and_an_expected_result():
    for t in hm.load_heldout_math():
        assert t.statement.strip()
        assert t.expected.strip()
        assert "?" in t.statement          # a question, not a fragment
        assert t.answer_kind in hm.ANSWER_KINDS
        # canonical: re-rendering the answer changes nothing
        assert hm.canonical_answer(t.expected, t.answer_kind, t.task_id) == t.expected


def test_ids_are_contiguous_unique_and_domains_balanced():
    suite = hm.load_heldout_math()
    ids = [t.task_id for t in suite]
    assert ids == [f"hm-{i:03d}" for i in range(1, len(suite) + 1)]
    assert len(set(ids)) == len(ids)
    assert suite.domains() == {d: 7 for d in hm.DOMAINS}
    assert {t.answer_kind for t in suite} == set(hm.ANSWER_KINDS)


# Independent re-derivations, deliberately by a *different* route than the one
# that produced the fixture (closed-form series sums instead of iterating,
# recurrence/inclusion-exclusion instead of enumeration, etc.), so a typo in
# the fixture cannot agree with itself. Keyed by task id; the subset covers
# every domain and both answer kinds.
INDEPENDENT = {
    # arithmetic series: n*(first+last)/2
    "hm-001": str((83 - 17 + 1) * (17 + 83) // 2),
    "hm-002": str(40 * (2 + 80) // 2),
    "hm-003": str(30 ** 2),                        # first n odds sum to n^2
    "hm-004": str(25 * 26 * 51 // 6),              # n(n+1)(2n+1)/6
    "hm-006": str(3 * (2 ** 10 - 1)),              # geometric series
    "hm-007": str(-(100 // 2)),
    # modular: Fermat/Euler reductions, checked by direct powering
    "hm-008": str(pow(7, 100, 13)),
    "hm-009": str(pow(3, 50, 100)).zfill(2).lstrip("0"),
    "hm-011": str(pow(2, 100, 125)),
    "hm-017": str(1000 * (1 - Fraction(1, 2)) * (1 - Fraction(1, 5))),  # Euler product
    "hm-019": str(len([p for p in range(2, 101)
                       if all(p % d for d in range(2, int(p ** 0.5) + 1))])),
    "hm-021": str(sum(map(int, str(math.factorial(20))))),
    # combinatorics
    "hm-022": str(math.factorial(15) // (math.factorial(6) * math.factorial(9))),
    "hm-024": str(math.factorial(20) // (math.factorial(11) * math.factorial(10))),
    "hm-025": str(sum((-1) ** k * math.factorial(6) // math.factorial(k)
                      for k in range(7))),         # derangements by inclusion-exclusion
    "hm-026": str(math.factorial(13) // (math.factorial(8) * math.factorial(5))),
    # algebra, checked by substitution
    "hm-029": str(60 // 3),
    "hm-030": str(max(5, 6)),
    "hm-034": str(48 * 3 // 4),                    # 7a/3 - a = 4a/3 = 48
    # probability
    "hm-036": str(Fraction(math.factorial(5), math.factorial(3) * math.factorial(2) * 32)),
    "hm-037": str(Fraction(1) - Fraction(5, 6) ** 2),
    "hm-039": str(Fraction(13 * 12, 52 * 51)),
    # geometry
    "hm-044": str(math.isqrt(20 ** 2 + 21 ** 2)),
    "hm-045": str(12 * 180 - 360),
    "hm-046": str(round((486 / 6) ** 1.5)),
    "hm-048": str(math.comb(10, 2) - 10),
    # word problems
    "hm-050": str(round(210 / 3.5)),
    "hm-051": str(round(240 * (1 - Fraction(15, 100)))),
    "hm-054": str(15 + 7 * 1 - 14),                # sum - new average*7
}


@pytest.mark.parametrize("task_id", sorted(INDEPENDENT))
def test_expected_answer_is_independently_reproducible(task_id):
    task = hm.load_heldout_math().by_id()[task_id]
    assert task.expected == INDEPENDENT[task_id], task.statement


def test_fractions_are_lowest_terms_and_never_integral():
    for t in hm.load_heldout_math():
        if t.answer_kind != "fraction":
            assert "/" not in t.expected
            continue
        num, den = (int(part) for part in t.expected.split("/"))
        assert den > 0 and math.gcd(num, den) == 1
        assert den != 1


def test_statements_are_unique_and_carry_no_answer():
    """A statement must not restate its own result, or the task is a lookup."""
    seen: set[str] = set()
    for t in hm.load_heldout_math():
        assert t.statement not in seen
        seen.add(t.statement)
        if len(t.expected) > 1:
            assert not re.search(rf"(?<![\w/.-]){re.escape(t.expected)}(?![\w/.-])",
                                 t.statement), t.task_id
        assert t.statement.isascii()


# ---------------------------------------------------------------------------
# Pins: the fixture cannot move on disk
# ---------------------------------------------------------------------------

def test_pins_match_the_committed_fixture():
    assert hm.HELDOUT_MATH_SHA256 == hm.file_sha256(FIXTURE)
    suite = hm.load_heldout_math()
    assert hm.HELDOUT_MANIFEST_SHA256 == hm.manifest_sha256(suite.tasks)
    assert suite.sha256 == hm.HELDOUT_MATH_SHA256


def test_committed_fixture_bytes_hash_to_the_pinned_value():
    """The pin is over the committed bytes, so a whitespace edit is drift too."""
    text = FIXTURE.read_text(encoding="utf-8")
    assert json.dumps(_doc(), indent=2) + "\n" == text
    assert text.endswith("\n")


def test_every_single_answer_edit_is_caught(tmp_path):
    suite = hm.load_heldout_math()
    for task in suite:
        doc = _doc()
        for row in doc["tasks"]:
            if row["task_id"] == task.task_id:
                row["expected"] = task.expected + "0"
        p = _write(tmp_path, doc)
        with pytest.raises(hm.FixtureDrift, match="fixture drift"):
            hm.load_heldout_math(path=p)


def test_whitespace_only_edit_is_caught(tmp_path):
    text = FIXTURE.read_text(encoding="utf-8")
    p = tmp_path / "heldout_math_tasks.json"
    p.write_text(text.replace('  "split"', '   "split"'), encoding="utf-8")
    with pytest.raises(hm.FixtureDrift, match="fixture drift"):
        hm.load_heldout_math(path=p)


def test_manifest_pin_catches_a_semantic_edit_the_byte_pin_is_given(tmp_path):
    """Passing the edited file's own byte pin still trips the semantic pin."""
    doc = _doc()
    doc["tasks"][0]["expected"] = "3351"
    p = _write(tmp_path, doc)
    with pytest.raises(hm.FixtureDrift, match="manifest drift"):
        hm.load_heldout_math(path=p, expected_sha256=hm.file_sha256(p))


def test_reformatting_keeps_the_manifest_but_moves_the_byte_pin(tmp_path):
    """The manifest pin is content; the byte pin is bytes. Distinct jobs."""
    p = tmp_path / "heldout_math_tasks.json"
    p.write_text(json.dumps(_doc(), separators=(",", ":")), encoding="utf-8")
    edited = hm.file_sha256(p)
    assert edited != hm.HELDOUT_MATH_SHA256
    with pytest.raises(hm.FixtureDrift, match="fixture drift"):
        hm.load_heldout_math(path=p)          # default byte pin refuses
    suite = hm.load_heldout_math(path=p, expected_sha256=edited)  # manifest pin holds
    assert hm.manifest_sha256(suite.tasks) == hm.HELDOUT_MANIFEST_SHA256


def test_missing_fixture_fails_closed(tmp_path):
    with pytest.raises(hm.FixtureDrift, match="missing"):
        hm.load_heldout_math(path=tmp_path / "nope.json")


def test_wrong_pin_fails_loudly():
    with pytest.raises(hm.FixtureDrift, match="fixture drift"):
        hm.load_heldout_math(expected_sha256="0" * 64)


# ---------------------------------------------------------------------------
# Structural rejects (a pinned file that is nonetheless not a benchmark)
# ---------------------------------------------------------------------------

def _unpinned(tmp_path: Path, doc: dict) -> hm.MathSuite:
    """Load with both pins satisfied, so only the structural checks can reject."""
    p = _write(tmp_path, doc)
    manifest = hashlib.sha256(json.dumps(
        [[t.get(k) for k in ("task_id", "domain", "statement", "expected", "answer_kind")]
         for t in sorted(doc["tasks"], key=lambda r: str(r.get("task_id")))],
        sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return hm.load_heldout_math(path=p, expected_sha256=hm.file_sha256(p),
                                expected_manifest_sha256=manifest)


def test_structurally_valid_document_loads(tmp_path):
    suite = _unpinned(tmp_path, _doc())
    assert len(suite) == len(_doc()["tasks"])


@pytest.mark.parametrize("key,want", [
    ("schema", "selfforge-heldout-math/2"),
    ("version", "HeldoutMath-2.0"),
    ("split", "train"),
])
def test_header_fields_are_pinned(tmp_path, key, want):
    doc = _doc()
    doc[key] = want
    with pytest.raises(ValueError, match=key):
        _unpinned(tmp_path, doc)


def test_fewer_than_50_tasks_is_not_a_benchmark(tmp_path):
    doc = _doc()
    doc["tasks"] = doc["tasks"][:49]
    with pytest.raises(ValueError, match="< required"):
        _unpinned(tmp_path, doc)


def test_duplicate_task_id_is_refused(tmp_path):
    doc = _doc()
    doc["tasks"][1]["task_id"] = doc["tasks"][0]["task_id"]
    with pytest.raises(ValueError, match="duplicate task id"):
        _unpinned(tmp_path, doc)


def test_dropped_task_breaks_id_contiguity(tmp_path):
    doc = _doc()
    del doc["tasks"][10]
    with pytest.raises(ValueError, match="not hm-001"):
        _unpinned(tmp_path, doc)


def test_dropped_domain_is_refused(tmp_path):
    doc = _doc()
    for row in doc["tasks"]:
        if row["domain"] == "word":
            row["domain"] = "geometry"
    with pytest.raises(ValueError, match="domains not covered"):
        _unpinned(tmp_path, doc)


def test_unknown_field_is_refused(tmp_path):
    doc = _doc()
    doc["tasks"][0]["answer"] = "3350"
    with pytest.raises(ValueError, match="unknown fields"):
        _unpinned(tmp_path, doc)


def test_missing_field_is_refused(tmp_path):
    doc = _doc()
    del doc["tasks"][0]["expected"]
    with pytest.raises(ValueError, match="missing"):
        _unpinned(tmp_path, doc)


@pytest.mark.parametrize("bad", [
    "03350", "+3350", " 3350", "3350.0", "3,350", "", "abc", "0x14",
])
def test_non_canonical_integer_answers_are_refused(tmp_path, bad):
    doc = _doc()
    doc["tasks"][0]["expected"] = bad
    with pytest.raises(ValueError):
        _unpinned(tmp_path, doc)


@pytest.mark.parametrize("bad", ["10/32", "5/16.0", "1/0", "4/8", "5/-16", "0.3125"])
def test_non_canonical_fraction_answers_are_refused(tmp_path, bad):
    doc = _doc()
    row = next(t for t in doc["tasks"] if t["task_id"] == "hm-036")
    row["expected"] = bad
    with pytest.raises(ValueError):
        _unpinned(tmp_path, doc)


def test_integral_fraction_answers_are_refused(tmp_path):
    doc = _doc()
    row = next(t for t in doc["tasks"] if t["task_id"] == "hm-036")
    row["expected"] = "4/2"
    with pytest.raises(ValueError, match="integral"):
        _unpinned(tmp_path, doc)


def test_invalid_json_fails_closed(tmp_path):
    """Either the pin or the parser refuses it -- never a bare JSONDecodeError."""
    p = tmp_path / "heldout_math_tasks.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(hm.FixtureDrift, match="fixture drift"):   # pin fires first
        hm.load_heldout_math(path=p)
    with pytest.raises(hm.FixtureDrift, match="not valid JSON"):  # parser, pin satisfied
        hm.load_heldout_math(path=p, expected_sha256=hm.file_sha256(p))


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def test_loading_is_deterministic_across_calls_and_processes():
    a = hm.load_heldout_math()
    b = hm.load_heldout_math()
    assert a.manifest() == b.manifest()
    assert a.sha256 == b.sha256
    out = subprocess.run([sys.executable, str(SCRIPT), "--receipt"],
                         capture_output=True, text=True, check=True)
    receipt = json.loads(out.stdout)
    assert receipt["tasks"] == len(a)
    assert receipt["fixture_sha256"] == hm.HELDOUT_MATH_SHA256
    assert receipt["manifest_sha256"] == hm.HELDOUT_MANIFEST_SHA256
    assert receipt["domains"] == a.domains()


def test_task_order_is_by_id_not_file_order(tmp_path):
    doc = _doc()
    doc["tasks"] = list(reversed(doc["tasks"]))
    assert [t.task_id for t in _unpinned(tmp_path, doc)] == [
        t.task_id for t in hm.load_heldout_math()]


def test_receipt_counts_cover_every_domain_and_kind():
    r = hm.build_receipt()
    assert r["schema"] == hm.SCHEMA
    assert set(r["domains"]) == set(hm.DOMAINS)
    assert sum(r["domains"].values()) == r["tasks"]
    assert set(r["answer_kinds"]) == set(hm.ANSWER_KINDS)
    assert sum(r["answer_kinds"].values()) == r["tasks"]


# ---------------------------------------------------------------------------
# In-memory immutability
# ---------------------------------------------------------------------------

def test_suite_rows_cannot_be_replaced_or_deleted():
    suite = hm.load_heldout_math()
    task = suite[0]
    with pytest.raises(TypeError, match="frozen"):
        suite[0] = task
    with pytest.raises(TypeError, match="frozen"):
        del suite[0]
    # Not a MutableSequence: the mutating API does not exist at all.
    for name in ("append", "extend", "insert", "sort", "reverse", "clear", "pop"):
        assert not hasattr(suite, name), name


def test_suite_attributes_are_read_only():
    suite = hm.load_heldout_math()
    with pytest.raises(TypeError, match="frozen"):
        suite._tasks = ()              # type: ignore[misc]
    with pytest.raises(TypeError, match="frozen"):
        suite.not_a_field = 1          # type: ignore[attr-defined]
    assert len(suite) == len(hm.load_heldout_math())
    suite_again = hm.load_heldout_math()   # a fresh suite is still constructible
    assert len(suite_again) == len(suite)


def test_task_rows_are_frozen():
    task = hm.load_heldout_math()[0]
    with pytest.raises(Exception) as exc:      # FrozenInstanceError
        task.expected = "0"
    assert "frozen" in str(exc.value).lower() or "cannot assign" in str(exc.value)
    assert not hasattr(task, "__dict__")       # slots: no dict to write through
    assert dataclasses.fields(task)            # and it is still a real dataclass


def test_mutating_a_returned_row_does_not_touch_the_suite():
    suite = hm.load_heldout_math()
    row = suite[0].to_row()
    row["expected"] = "999"
    assert suite[0].expected != "999"


def test_by_id_and_filter_return_copies():
    suite = hm.load_heldout_math()
    by_id = suite.by_id()
    by_id.clear()
    assert len(suite.by_id()) == len(suite)
    got = suite.filter(domain="geometry")
    got.clear()
    assert len(suite.filter(domain="geometry")) == 7
    with pytest.raises(ValueError, match="unknown"):
        suite.filter(domain="nope")


# ---------------------------------------------------------------------------
# Grading: exact rational equivalence, no string leniency, no guessing
# ---------------------------------------------------------------------------

def test_grade_accepts_equivalent_spellings():
    suite = hm.load_heldout_math()
    t = suite.by_id()["hm-001"]
    for answer in ("3350", "3350.", " 3350\n", "3,350", "\\boxed{3350}", "$3350$",
                   "3350 grams", "The answer is 3350."):
        if answer == "3350 grams" or answer == "The answer is 3350.":
            assert not hm.grade_answer(t, answer)   # prose is not a bare answer
        else:
            assert hm.grade_answer(t, answer), answer


def test_grade_accepts_equivalent_fractions_only():
    t = hm.load_heldout_math().by_id()["hm-036"]      # 5/16
    assert hm.grade_answer(t, "5/16")
    assert hm.grade_answer(t, "10/32")
    assert hm.grade_answer(t, "\\boxed{\\frac{5}{16}}")
    assert hm.grade_answer(t, "\\dfrac{10}{32}")
    assert not hm.grade_answer(t, "0.3125")           # decimals are not an answer
    assert not hm.grade_answer(t, "5/15")
    assert not hm.grade_answer(t, "16/5")


def test_grade_rejects_every_other_task_answer():
    suite = hm.load_heldout_math()
    answers = {t.expected for t in suite}
    for t in suite:
        for other in answers - {t.expected}:
            if not hm.grade_answer(t, other):
                continue
            # acceptable only when the two are the same rational
            assert Fraction(other) == Fraction(t.expected), (t.task_id, other)


@pytest.mark.parametrize("answer", ["", "   ", "no idea", "/", "1/0", "x", "\\boxed{}"])
def test_grade_never_raises_and_never_guesses(answer):
    for t in hm.load_heldout_math()[:5]:
        assert hm.grade_answer(t, answer) is False


def test_grade_is_deterministic():
    suite = hm.load_heldout_math()
    for t in suite:
        assert hm.grade_answer(t, t.expected)
        assert [hm.grade_answer(t, t.expected) for _ in range(3)] == [True] * 3


def test_prompt_asks_for_the_right_answer_form():
    suite = hm.load_heldout_math()
    assert "fraction in lowest terms" in suite.by_id()["hm-036"].to_prompt()
    assert "an integer" in suite.by_id()["hm-001"].to_prompt()
    assert suite.by_id()["hm-001"].to_prompt().startswith(suite.by_id()["hm-001"].statement)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_verify_and_list_exit_zero():
    for args in (["--verify"], ["--list"], ["--list", "--domain", "geometry"], ["--receipt"]):
        r = subprocess.run([sys.executable, str(SCRIPT), *args],
                           capture_output=True, text=True)
        assert r.returncode == 0, (args, r.stderr)


def test_cli_list_shows_50_plus_statements():
    r = subprocess.run([sys.executable, str(SCRIPT), "--list"],
                       capture_output=True, text=True, check=True)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("hm-")]
    assert len(lines) >= 50


def test_cli_fails_on_a_mutated_fixture(tmp_path):
    doc = _doc()
    doc["tasks"][0]["expected"] = "1"
    p = _write(tmp_path, doc)
    r = subprocess.run([sys.executable, str(SCRIPT), "--verify", "--fixture", str(p)],
                       capture_output=True, text=True)
    assert r.returncode == 1
    assert "fixture drift" in r.stderr


# ---------------------------------------------------------------------------
# Held-out task manifest file with per-task SHA256 checksums
# ---------------------------------------------------------------------------

def test_manifest_file_exists_and_matches_committed_tasks():
    manifest_path = hm.MANIFEST_PATH
    assert manifest_path.is_file()
    assert hm.file_sha256(manifest_path) == hm.HELDOUT_MANIFEST_FILE_SHA256
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    suite = hm.load_from_manifest(manifest_path)
    assert doc["schema"] == hm.MANIFEST_SCHEMA
    assert doc["version"] == hm.VERSION
    assert doc["split"] == hm.SPLIT
    assert doc["fixture"] == FIXTURE.name
    assert doc["fixture_sha256"] == hm.HELDOUT_MATH_SHA256
    assert doc["manifest_sha256"] == hm.HELDOUT_MANIFEST_SHA256
    assert doc["task_count"] == len(suite) == 56
    assert len(doc["tasks"]) == len(suite)
    for entry, task in zip(doc["tasks"], suite, strict=True):
        assert entry["task_id"] == task.task_id
        assert entry["domain"] == task.domain
        assert entry["answer_kind"] == task.answer_kind
        assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
        assert entry["sha256"] == hm.task_sha256(task)
    assert hm.build_manifest(suite) == doc
    assert json.dumps(doc, indent=2) + "\n" == manifest_path.read_text(encoding="utf-8")
    assert suite.manifest_path == manifest_path
    assert suite.manifest_file_sha256 == hm.HELDOUT_MANIFEST_FILE_SHA256


def test_manifest_load_refuses_missing_tampered_and_traversal(tmp_path):
    with pytest.raises(hm.FixtureDrift, match="manifest missing"):
        hm.load_from_manifest(tmp_path / "missing.json")

    shutil_fixture = tmp_path / FIXTURE.name
    shutil_fixture.write_bytes(FIXTURE.read_bytes())
    doc = json.loads(hm.MANIFEST_PATH.read_text(encoding="utf-8"))

    # Tampering with a single task checksum trips the file pin first...
    tampered = json.loads(json.dumps(doc))
    tampered["tasks"][0]["sha256"] = "0" * 64
    mp = tmp_path / "heldout_math_manifest.json"
    mp.write_text(json.dumps(tampered, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(hm.FixtureDrift, match="manifest file drift"):
        hm.load_from_manifest(mp)
    # ...and still fails on the per-task checksum even when the file pin is given.
    with pytest.raises(hm.FixtureDrift, match="hm-001"):
        hm.load_from_manifest(mp, expected_manifest_file_sha256=hm.file_sha256(mp))

    # Path traversal in the fixture reference is refused.
    traversal = json.loads(json.dumps(doc))
    traversal["fixture"] = "../heldout_math_tasks.json"
    mp.write_text(json.dumps(traversal, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="relative path"):
        hm.load_from_manifest(mp, expected_manifest_file_sha256=hm.file_sha256(mp))


def test_cli_verify_accepts_manifest_and_refuses_tampered(tmp_path):
    r = subprocess.run(
        [sys.executable, str(SCRIPT), "--verify", "--manifest", str(hm.MANIFEST_PATH)],
        capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stderr
    receipt = json.loads(r.stdout)
    assert receipt["manifest_file"] == hm.MANIFEST_PATH.name
    assert receipt["manifest_file_sha256"] == hm.HELDOUT_MANIFEST_FILE_SHA256

    doc = json.loads(hm.MANIFEST_PATH.read_text(encoding="utf-8"))
    doc["tasks"][0]["sha256"] = "f" * 64
    bad = tmp_path / "heldout_math_manifest.json"
    bad.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    r_bad = subprocess.run(
        [sys.executable, str(SCRIPT), "--verify", "--manifest", str(bad)],
        capture_output=True, text=True,
    )
    assert r_bad.returncode == 1
    assert "drift" in r_bad.stderr


# ---------------------------------------------------------------------------
# The split is fenced off from training corpora (firewall wiring)
# ---------------------------------------------------------------------------

def test_hygiene_benchmark_loads_and_names_itself():
    import gen8_dataset_hygiene as hy
    bench = hy.bench_heldout_math()
    assert bench["name"] == "heldout-math"
    assert bench["split"] == hm.SPLIT
    assert bench["prefixes"] == (hm.TASK_ID_PREFIX,)
    assert len(bench["ids"]) == len(hm.load_heldout_math())
    assert "hm-001" in bench["ids"]


def test_hygiene_protects_the_split_without_being_asked():
    """Like OptBench-v5h and OptBench-Apple, it is always in the bench set."""
    import gen8_dataset_hygiene as hy
    assert "heldout-math" in hy.heldout_benches()


def test_hygiene_flags_a_leaked_statement(tmp_path):
    import gen8_dataset_hygiene as hy
    task = hm.load_heldout_math()[0]
    traces = tmp_path / "traces.jsonl"
    traces.write_text(
        json.dumps({"prompt": task.statement, "completion": task.expected}) + "\n"
        + json.dumps({"prompt": "Refactor the pagination helper"}) + "\n",
        encoding="utf-8")
    assert hy.main(["--traces", str(traces),
                    "--out-dir", str(tmp_path / "out")]) == 1
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert report["counts"]["contaminated"] == 1
    assert report["contamination"][0]["hits"][0]["bench"] == "heldout-math"
