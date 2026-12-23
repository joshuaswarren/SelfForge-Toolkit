"""Tests for scripts/rule_quality.py: the goodware zero-FP promotion gate
(argus-vr-agent port, Joshua #14477)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import rule_quality as rq

GOODWARE = [
    "def helper(x):\n    return x + 1\n",
    "readme: plain documentation text, nothing to flag",
    "a third benign entry mentioning eval and pass_rate",
]


def test_a_clean_rule_promotes():
    v = rq.quality_gate(r"rm -rf /", GOODWARE)
    assert v["promote"] is True
    assert v["compile_ok"] is True
    assert v["goodware_checked"] == len(GOODWARE)
    assert v["goodware_hits"] == 0


def test_a_rule_that_fires_on_goodware_holds():
    v = rq.quality_gate(r"eval", GOODWARE)
    assert v["promote"] is False
    assert v["goodware_hits"] >= 1
    assert v["hit_locations"]
    # entries the rule missed still count as checked
    assert v["goodware_checked"] == len(GOODWARE) - len(v["hit_locations"])


def test_an_uncompilable_rule_never_promotes():
    v = rq.quality_gate(r"([unclosed", GOODWARE)
    assert v["compile_ok"] is False and v["promote"] is False
    assert v["goodware_checked"] == 0  # nothing was scanned


def test_an_empty_corpus_holds_zero_fp_is_unproven():
    v = rq.quality_gate(r"anything", [])
    assert v["compile_ok"] is True and v["promote"] is False


def test_an_unreadable_corpus_entry_fails_closed(tmp_path):
    good = tmp_path / "good.txt"
    good.write_text("benign corpus entry")
    missing = tmp_path / "gone.txt"          # a path that cannot be read
    v = rq.quality_gate(r"zzz", [good, missing])
    assert v["goodware_checked"] == 1
    assert v["unreadable"] == 1
    assert v["promote"] is False


def test_corpus_paths_are_read_as_files(tmp_path):
    f = tmp_path / "benign.py"
    f.write_text("print('hello')\n")
    v = rq.quality_gate(r"malware_marker", [f])
    assert v["promote"] is True and v["goodware_checked"] == 1
    f.write_text("contains malware_marker now")
    v2 = rq.quality_gate(r"malware_marker", [f])
    assert v2["promote"] is False and v2["goodware_hits"] == 1


def test_hit_locations_name_the_offending_entries():
    bad = "this benign file trips the TESTRULE marker"
    v = rq.quality_gate(r"TESTRULE", GOODWARE + [bad])
    locs = {loc["entry"] for loc in v["hit_locations"]}
    assert locs == {f"corpus[{len(GOODWARE)}]"}
    assert v["hit_locations"][0]["hits"] == 1
