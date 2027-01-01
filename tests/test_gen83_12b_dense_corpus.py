"""The Gen-8.3 12B-Dense corpus builder never ships a duplicate training row.

The Gen-8.3 release gate's holdout audit requires the training corpus to pass
admission with zero rejections. The first build (SHA-256 ``c60cd5fe…``) carried
19 exact-duplicate ``general/capital-*`` rows, which held every checkpoint
trained on it. These tests pin the fix: one city per capitals row, a
content-uniqueness guard in ``build``, byte reproducibility, and the committed
file matching the config's pinned digest.
"""
import hashlib
import importlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import gen83_12b_dense_corpus as corpus  # noqa: E402

CORPUS = ROOT / "data" / "gen83_12b_dense_corpus.jsonl"
CONFIG = ROOT / "configs" / "gen83-12b-dense-run.json"


def _content(row: dict) -> str:
    return json.dumps(row["messages"], sort_keys=True)


def test_build_is_byte_reproducible_and_matches_the_committed_file():
    first = "".join(json.dumps(r, sort_keys=True) + "\n" for r in corpus.build())
    second = "".join(json.dumps(r, sort_keys=True) + "\n" for r in corpus.build())
    assert first == second
    assert first.encode("utf-8") == CORPUS.read_bytes()


def test_no_duplicate_row_ids_or_row_content():
    rows = corpus.build()
    assert len({r["id"] for r in rows}) == len(rows)
    assert len({_content(r) for r in rows}) == len(rows)
    for row in rows:
        assert [m["role"] for m in row["messages"]] == ["user", "assistant"]
        assert all(m["content"].strip() for m in row["messages"])


def test_capitals_never_repeat_a_city():
    capitals = [r for r in corpus.build() if r["id"].startswith("general/capital-")]
    assert len(capitals) == corpus.GENERAL_ROWS // 4
    assert len({_content(r) for r in capitals}) == len(capitals)
    assert corpus.GENERAL_ROWS // 4 <= len(corpus.CITIES)


def test_row_counts_and_the_config_digest_match_the_committed_file():
    rows = corpus.build()
    assert {split: sum(r["split"] == split for r in rows) for split in ("train", "val")} == {
        "train": 649, "val": 80}
    digest = hashlib.sha256(CORPUS.read_bytes()).hexdigest()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    assert config["dataset"]["sha256"] == digest
    assert config["dataset"]["rows"] == len(rows)
    assert digest != "c60cd5fe8f39f3a0c79a120d3c9605431288dd7a644e9f2e92889a268478efab"


def test_build_refuses_a_duplicate_payload_under_a_fresh_id(monkeypatch):
    original = corpus._general_rows
    twin = {"id": "general/twin-000",
            "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]}

    def duplicated(rng):
        return original(rng) + [twin, dict(twin, id="general/twin-001")]

    monkeypatch.setattr(corpus, "_general_rows", duplicated)
    with pytest.raises(SystemExit, match="duplicate row content"):
        corpus.build()


def test_builder_module_is_the_script_on_disk():
    # The builder is also run as a script; keep the imported module honest.
    spec = importlib.util.find_spec("scripts.gen83_12b_dense_corpus")
    assert Path(spec.origin) == ROOT / "scripts" / "gen83_12b_dense_corpus.py"
