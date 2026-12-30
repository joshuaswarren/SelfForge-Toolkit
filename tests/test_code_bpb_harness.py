"""Tests for scripts/code_bpb_harness.py — private/diff code BPB with repo CIs.

Run: python3 -m pytest tests/test_code_bpb_harness.py
"""
from __future__ import annotations

import json
import math
import random
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import code_bpb_harness as cb  # noqa: E402

TEXT_A = "\n".join(f"line {i} of alpha" for i in range(60)) + "\n"
TEXT_B = "\n".join(f"line {i} of beta" for i in range(60)) + "\n"


# ---------------------------------------------------------------------------
# report


def _rec(item_id, repo, side, nats, n_bytes):
    return {"item_id": item_id, "repo": repo, "side": side, "nats": nats, "bytes": n_bytes}


def _sides():
    # private: r1 100 bytes at 1 nat/byte, r2 300 bytes at 2 nats/byte
    # diff:    r3 100 bytes at 3 nats/byte, r4 100 bytes at 1 nat/byte
    return cb.load_records([
        _rec("a1", "r1", "private_file", 100, 100), _rec("a2", "r2", "private_file", 600, 300),
        _rec("d1", "r3", "recent_diff", 300, 100), _rec("d2", "r4", "recent_diff", 100, 100),
    ])


def test_side_and_combined_bpb_are_byte_weighted():
    report = cb.bpb_report(_sides(), bootstraps=200)
    assert report["sides"]["private_file"]["bpb"] == pytest.approx((100 + 600) / (400 * cb.LN2))
    assert report["sides"]["recent_diff"]["bpb"] == pytest.approx(2.0 / cb.LN2)
    assert report["combined"]["bpb"] == pytest.approx(
        0.5 * (700 / (400 * cb.LN2)) + 0.5 * (2.0 / cb.LN2))


def test_per_repo_rows_and_counts():
    report = cb.bpb_report(_sides(), bootstraps=200)
    assert {(r["side"], r["repo"], r["items"]) for r in report["repos"]} == {
        ("private_file", "r1", 1), ("private_file", "r2", 1),
        ("recent_diff", "r3", 1), ("recent_diff", "r4", 1)}
    assert report["sides"]["private_file"]["n_items"] == 2
    assert report["sides"]["private_file"]["n_bytes"] == 400


def test_identical_repos_give_a_zero_width_ci():
    rows = [_rec("x1", "r1", "private_file", 100, 100), _rec("x2", "r2", "private_file", 100, 100),
            _rec("y1", "r3", "recent_diff", 100, 100), _rec("y2", "r4", "recent_diff", 100, 100)]
    report = cb.bpb_report(cb.load_records(rows), bootstraps=200)
    assert report["combined"]["ci95"] == [report["combined"]["bpb"]] * 2


def test_heterogeneous_repos_give_a_wide_ci_and_the_point_sits_inside():
    report = cb.bpb_report(_sides(), bootstraps=2000)
    lo, hi = report["combined"]["ci95"]
    assert hi > lo
    assert lo <= report["combined"]["bpb"] <= hi


def test_a_heterogeneous_side_gets_a_nonzero_ci_of_its_own():
    rows = [_rec("a1", "r1", "private_file", 100, 100), _rec("a2", "r2", "private_file", 300, 100),
            _rec("d1", "r3", "recent_diff", 200, 100), _rec("d2", "r4", "recent_diff", 200, 100)]
    report = cb.bpb_report(cb.load_records(rows), bootstraps=500)
    side = report["sides"]["private_file"]
    # Reusing the point estimate for every draw would collapse this to zero width.
    assert side["ci95"][0] < side["bpb"] < side["ci95"][1]


def _legacy_sample_bpb(repos, rng):
    """Seeded record-by-record reference, independent of report aggregation."""
    names = sorted(repos)
    selected = {name: repos[name] for name in (rng.choice(names) for _ in names)}
    records = [r for items in selected.values() for r in items.values()]
    return sum(r["nats"] for r in records) / (sum(r["bytes"] for r in records) * cb.LN2)


def test_ci_is_percentile_not_extreme():
    # Replicate the seeded draws and require the 2.5/97.5 percentiles, not the
    # observed minimum and maximum of the bootstrap samples.
    rows = ([_rec(f"a{i}", f"p{i}", "private_file", rate * 100, 100) for i, rate in enumerate((1.0, 2.0, 3.0, 4.0))]
            + [_rec(f"d{i}", f"q{i}", "recent_diff", rate * 100, 100) for i, rate in enumerate((1.5, 2.5, 3.5, 4.5))])
    sides = cb.load_records(rows)
    weight, bootstraps, seed = 0.5, 1000, 7
    report = cb.bpb_report(sides, private_weight=weight, bootstraps=bootstraps, seed=seed)
    rng = random.Random(seed)
    samples = sorted(
        weight * _legacy_sample_bpb(sides["private_file"], rng)
        + (1 - weight) * _legacy_sample_bpb(sides["recent_diff"], rng)
        for _ in range(bootstraps))
    lo, hi = report["combined"]["ci95"]
    assert samples[0] < lo < samples[-1]      # percentiles, not the extremes
    assert lo == samples[math.floor(0.025 * bootstraps)]
    assert hi == samples[math.ceil(0.975 * bootstraps) - 1]


@pytest.mark.parametrize("bootstraps", [1, 41, 160])
def test_bootstrap_matches_record_reference_for_uneven_repos(bootstraps):
    # Unsorted names and different repo counts per side expose accidental
    # changes in the draw stream. Vary both byte counts and item losses.
    sides = cb.load_records(
        _rec(f"i{item}", f"r{repo}", side, (1 + item + repo**2) / 13, 60 + item * repo)
        for side, n_repos in zip(cb.SIDES, (7, 4))
        for repo in reversed(range(n_repos))
        for item in range(2 + repo)
    )
    seed, weight = 13, 0.73
    report = cb.bpb_report(sides, private_weight=weight, bootstraps=bootstraps, seed=seed)
    rng = random.Random(seed)
    samples = [
        (_legacy_sample_bpb(sides["private_file"], rng), _legacy_sample_bpb(sides["recent_diff"], rng))
        for _ in range(bootstraps)
    ]

    def percentile_pair(values):
        values = sorted(values)
        return [values[math.floor(0.025 * bootstraps)], values[math.ceil(0.975 * bootstraps) - 1]]

    assert report["sides"]["private_file"]["ci95"] == pytest.approx(
        percentile_pair(p for p, _ in samples), rel=1e-14)
    assert report["sides"]["recent_diff"]["ci95"] == pytest.approx(
        percentile_pair(d for _, d in samples), rel=1e-14)
    assert report["combined"]["ci95"] == pytest.approx(
        percentile_pair(weight * p + (1 - weight) * d for p, d in samples), rel=1e-14)


def test_report_does_not_revisit_items_during_bootstrap():
    class TrackedItems(dict):
        scans = 0

        def values(self):
            self.scans += 1
            return super().values()

    sides = {side: {name: TrackedItems(items) for name, items in repos.items()}
             for side, repos in _sides().items()}
    cb.bpb_report(sides, bootstraps=123)
    assert all(items.scans <= 2 for repos in sides.values() for items in repos.values())


def test_bootstrap_uses_seed():
    intervals = {tuple(cb.bpb_report(_sides(), bootstraps=1, seed=seed)["combined"]["ci95"])
                 for seed in range(10)}
    assert len(intervals) > 1


def test_ci_is_deterministic_per_seed():
    a = cb.bpb_report(_sides(), bootstraps=500, seed=1)["combined"]["ci95"]
    b = cb.bpb_report(_sides(), bootstraps=500, seed=1)["combined"]["ci95"]
    assert a == b


def test_one_repo_per_side_is_refused():
    with pytest.raises(ValueError, match="recent_diff has 1 repo"):
        cb.load_records([_rec("a", "r1", "private_file", 1, 1), _rec("b", "r2", "private_file", 1, 1),
                         _rec("c", "r3", "recent_diff", 1, 1)])


@pytest.mark.parametrize("mutate,pattern", [
    (lambda rows: rows + [_rec("a1", "r1", "private_file", 1, 1)], r"duplicate item_id"),
    (lambda rows: [dict(r, side="web") for r in rows], r"side must be"),
    (lambda rows: [dict(r, nats=-1) for r in rows], r"nats must be"),
    (lambda rows: [dict(r, nats=float("nan")) for r in rows], r"nats must be"),
    (lambda rows: [dict(r, nats=True) for r in rows], r"nats must be"),
    (lambda rows: [dict(r, bytes=0) for r in rows], r"bytes must be"),
    (lambda rows: [dict(r, bytes=10.5) for r in rows], r"bytes must be"),
    (lambda rows: [dict(r, repo="") for r in rows], r"repo and an item_id"),
    (lambda rows: [dict(r, item_id="") for r in rows], r"repo and an item_id"),
])
def test_bad_records_are_refused(mutate, pattern):
    with pytest.raises(ValueError, match=pattern):
        cb.load_records(mutate([_rec("a1", "r1", "private_file", 1, 1),
                                _rec("a2", "r2", "private_file", 1, 1),
                                _rec("d1", "r3", "recent_diff", 1, 1),
                                _rec("d2", "r4", "recent_diff", 1, 1)]))


@pytest.mark.parametrize("kw", [{"private_weight": 0.0}, {"private_weight": 1.0}, {"bootstraps": 0}])
def test_bad_report_settings_are_refused(kw):
    with pytest.raises(ValueError):
        cb.bpb_report(_sides(), **kw)


# ---------------------------------------------------------------------------
# build


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_build_private_walks_and_filters(tmp_path):
    repo = tmp_path / "secretlib"
    _write(repo / "pkg" / "good.py", TEXT_A)
    _write(repo / "pkg" / ".hidden.py", TEXT_A)
    _write(repo / ".git" / "config", TEXT_A)
    _write(repo / "pkg" / "tiny.py", "x=1\n")
    _write(repo / "pkg" / "big.py", "y\n" * 60_000)
    (repo / "pkg" / "blob.py").write_bytes(b"\0" + b"z" * 400)
    items = cb.build_private([repo])
    assert [i["item_id"] for i in items] == ["priv:secretlib:pkg/good.py"]
    assert items[0]["repo"] == "secretlib" and items[0]["side"] == "private_file"
    assert items[0]["context"] == "" and items[0]["target"] == TEXT_A


def test_build_git_makes_items_from_recent_changes(tmp_path):
    repo = tmp_path / "publiclib"
    for command in (
        ["init", "-q", str(repo)],
        ["-C", str(repo), "config", "user.email", "t@t"], ["-C", str(repo), "config", "user.name", "t"],
        ["-C", str(repo), "add", "."],
    ):
        subprocess.run(["git", *command], check=True)
    _write(repo / "mod.py", "def f():\n    return 1\n")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "v1"], check=True)
    _write(repo / "mod.py", "def f():\n    return 2\n\n\ndef g():\n    return 3\n")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "v2"], check=True)
    items = cb.build_git([repo], since_days=3650)
    assert len(items) == 1
    item = items[0]
    assert item["side"] == "recent_diff" and item["repo"] == "publiclib"
    assert item["context"] == "def f():\n    return 1\n"
    # The target is the changed region: the unchanged "def f():" line stays out.
    assert item["target"] == "    return 2\n\n\ndef g():\n    return 3\n"
    assert ":" in item["item_id"] and item["item_id"].startswith("publiclib:")


def test_build_git_skips_pure_deletions_and_old_commits(tmp_path):
    repo = tmp_path / "publiclib"
    for command in (["init", "-q", str(repo)], ["-C", str(repo), "config", "user.email", "t@t"],
                    ["-C", str(repo), "config", "user.name", "t"]):
        subprocess.run(["git", *command], check=True)
    _write(repo / "keep.py", TEXT_A)
    gone = _write(repo / "gone.py", TEXT_B)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "v1"], check=True)
    gone.unlink()
    _write(repo / "keep.py", TEXT_A + "# trailing\n")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    env_newer = ["-C", str(repo), "commit", "-qm", "v2"]
    subprocess.run(["git", *env_newer], check=True)
    items = cb.build_git([repo], since_days=3650)
    # The deletion is skipped; the modification to keep.py is the only item.
    assert len(items) == 1 and items[0]["item_id"].startswith("publiclib:")
    assert items[0]["target"] == "# trailing\n"


def test_changed_region_is_only_the_replaced_lines():
    old, new = "a\nb\nc\nd\n", "a\nX\nY\nc\nd\n"
    assert cb._changed_region(old, new) == "X\nY\n"
    assert cb._changed_region(new, old) == "b\n"
    assert cb._changed_region("same\n", "same\n") == ""


# ---------------------------------------------------------------------------
# score


class _FakeTokenizer:
    bos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 6 + 1 for c in text]}


class _FakeModel:
    """Uniform logits over a 6-token vocabulary: NLL per token is log(6)."""

    def __init__(self):
        self.seen = None

    def eval(self):
        return self

    def __call__(self, ids):
        import torch

        self.seen = ids.clone()
        return type("Out", (), {"logits": torch.zeros(ids.shape[0], ids.shape[1], 6)})()


def test_score_is_nats_sum_over_target_tokens():
    tok, model = _FakeTokenizer(), _FakeModel()
    item = {"item_id": "i", "repo": "r", "side": "private_file", "context": "", "target": "abc"}
    records = list(cb.score_items(model, tok, [item]))
    assert records[0]["nats"] == pytest.approx(3 * math.log(6))
    assert records[0]["bytes"] == 3


def test_score_prepends_bos_when_the_context_is_empty():
    tok, model = _FakeTokenizer(), _FakeModel()
    item = {"item_id": "i", "repo": "r", "side": "private_file", "context": "", "target": "ab"}
    assert list(cb.score_items(model, tok, [item]))[0]["nats"] == pytest.approx(2 * math.log(6))


def test_score_keeps_the_target_and_truncates_context_from_the_left():
    tok, model = _FakeTokenizer(), _FakeModel()
    context, target = "abcdefghij" * 50, "abc"
    item = {"item_id": "i", "repo": "r", "side": "recent_diff", "context": context, "target": target}
    records = list(cb.score_items(model, tok, [item], max_len=20))
    assert records[0]["nats"] == pytest.approx(3 * math.log(6))
    # The kept context is the LAST 17 characters, next to the untouched target.
    expected = tok(context[-17:], add_special_tokens=False)["input_ids"] + tok(target, add_special_tokens=False)["input_ids"]
    assert list(model.seen[0]) == expected


def test_score_refuses_an_empty_target_and_an_oversized_one():
    tok, model = _FakeTokenizer(), _FakeModel()
    with pytest.raises(ValueError, match="tokenizes to nothing"):
        list(cb.score_items(model, tok, [{"item_id": "i", "repo": "r", "side": "private_file",
                                          "context": "ctx", "target": ""}]))
    with pytest.raises(ValueError, match="exceeds max_len"):
        list(cb.score_items(model, tok, [{"item_id": "i", "repo": "r", "side": "private_file",
                                          "context": "", "target": "word " * 50}], max_len=10))


# ---------------------------------------------------------------------------
# CLI


def _write_jsonl(path: Path, rows: list[dict]) -> str:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def test_report_cli_writes_the_receipt(tmp_path):
    rows = [_rec("a1", "r1", "private_file", 100, 100), _rec("a2", "r2", "private_file", 600, 300),
            _rec("d1", "r3", "recent_diff", 300, 100), _rec("d2", "r4", "recent_diff", 100, 100)]
    out = tmp_path / "out"
    rc = cb.main(["report", "--losses", _write_jsonl(tmp_path / "l.jsonl", rows),
                  "--bootstraps", "200", "--out-dir", str(out)])
    assert rc == 0
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["schema"] == cb.SCHEMA
    assert report["settings"]["seed"] == cb.DEFAULT_SEED


def test_report_cli_bad_input_exits_2(tmp_path):
    with pytest.raises(SystemExit) as e:
        cb.main(["report", "--losses", _write_jsonl(tmp_path / "l.jsonl", [_rec("a", "r", "private_file", 1, 1)]),
                 "--out-dir", str(tmp_path / "out")])
    assert e.value.code == 2
    assert not (tmp_path / "out").exists()


def test_build_cli_requires_a_source(tmp_path):
    with pytest.raises(SystemExit) as e:
        cb.main(["build", "--out", str(tmp_path / "items.jsonl")])
    assert e.value.code == 2
