"""Unit tests for MemoraX W1 (memorax_writer_sft) helpers and the
gguf_delta_graft rollback machinery exercised only indirectly by the
fixture-heavy graft suite.

W1 pins: JS trim/length semantics remnic relies on (UTF-16 units, the
exact JavaScript whitespace set), fence neutralization, and the canonical
completion's asymmetric trimming.

Graft pins: the rollback-link preflight, the target-generation TOCTOU
guard, dead-graft cleanup matching, the base/overlap/output refusals,
the manifest validator's BadInput branches, and the release-state triage.
"""
import datetime
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import gguf_delta_graft as g  # noqa: E402
import memorax_writer_sft as w1  # noqa: E402


# ---------------------------------------------------------------------------
# MemoraX W1 — JavaScript semantics the remnic contract is written in
# ---------------------------------------------------------------------------

def test_js_trim_uses_the_javascript_whitespace_set():
    # space, tab, NBSP, line separator, BOM are all JS whitespace
    assert w1.js_trim("  hi  ") == "hi"
    assert w1.js_trim(" hi ") == "hi"
    assert w1.js_trim(" hi ") == "hi"
    assert w1.js_trim("﻿hi﻿") == "hi"
    # a zero-width space is NOT JS whitespace: it must survive the trim
    assert w1.js_trim("​hi​") == "​hi​"


def test_js_length_counts_utf16_units_not_codepoints():
    assert w1.js_length("abc") == 3
    # an astral character is two UTF-16 units in JavaScript
    assert w1.js_length("a💡b") == 4
    # JSON can carry a lone surrogate: it is one unit, not an error
    assert w1.js_length("x\ud800y") == 3


def test_neutralize_fences_brackets_every_tag_inside_a_turn():
    assert w1.neutralize_fences("a <CURRENT_TURN> b") == "a [CURRENT_TURN] b"
    assert w1.neutralize_fences("</PRIOR_TURNS>") == "[PRIOR_TURNS]"
    assert w1.neutralize_fences("no tags <here>") == "no tags <here>"


def test_canonical_completion_fixes_field_order_and_trims_selectively():
    memory = {"category": "preference", "content": "  likes tea  ",
              "entityRef": "  josh  ", "confidence": 0.9,
              "quote": "  likes tea  "}
    out = w1.canonical_completion([memory])
    parsed = __import__("json").loads(out)
    m = parsed["memories"][0]
    assert list(m) == list(w1.CONTRACT_FIELDS)
    assert m["content"] == "likes tea" and m["entityRef"] == "josh"
    # the quote is a verbatim span of the turn and is NOT trimmed
    assert m["quote"] == "  likes tea  "
    assert m["confidence"] == 0.9 and m["category"] == "preference"
    assert __import__("json").loads(w1.canonical_completion([])) == {"memories": []}


# ---------------------------------------------------------------------------
# graft rollback — _try_rollback_link
# ---------------------------------------------------------------------------

def test_try_rollback_link_makes_and_removes_a_second_name(tmp_path):
    target = tmp_path / "model.gguf"
    target.write_bytes(b"old")
    name = tmp_path / "probe.tmp"
    g._try_rollback_link(target, name)
    assert target.read_bytes() == b"old" and not name.exists()


def test_try_rollback_link_refuses_a_filesystem_without_links(tmp_path, monkeypatch):
    target = tmp_path / "model.gguf"
    target.write_bytes(b"old")
    monkeypatch.setattr(g.os, "link", lambda *a, **k: (_ for _ in ()).throw(OSError(95, "Operation not supported")))
    with pytest.raises(g.Refused, match="no second name .* Nothing was written"):
        g._try_rollback_link(target, tmp_path / "probe.tmp")


def test_try_rollback_link_lets_an_existing_name_raise(tmp_path):
    target = tmp_path / "model.gguf"
    taken = tmp_path / "probe.tmp"
    target.write_bytes(b"old")
    taken.write_bytes(b"in the way")
    with pytest.raises(FileExistsError):
        g._try_rollback_link(target, taken)
    assert taken.read_bytes() == b"in the way"  # nothing was touched


# ---------------------------------------------------------------------------
# graft rollback — _target_generation / _require_same_target
# ---------------------------------------------------------------------------

def test_target_generation_reports_link_and_identity(tmp_path):
    target = tmp_path / "model.gguf"
    target.write_bytes(b"old")
    is_link, entry, pointed = g._target_generation(target)
    assert is_link is False and entry == pointed
    link = tmp_path / "alias.gguf"
    link.symlink_to(target)
    is_link, entry, pointed = g._target_generation(link)
    assert is_link is True and entry != pointed  # the link itself vs the file it names


def test_target_generation_ignores_ctime_and_notices_mtime(tmp_path):
    target = tmp_path / "model.gguf"
    target.write_bytes(b"old")
    before = g._target_generation(target)
    assert g._target_generation(target) == before
    target.write_bytes(b"old and changed, longer")
    assert g._target_generation(target) != before


def test_require_same_target_refuses_a_swap_or_a_delete(tmp_path):
    target = tmp_path / "model.gguf"
    target.write_bytes(b"old")
    expected = g._target_generation(target)
    g._require_same_target(target, expected)  # unchanged: returns quietly
    target.write_bytes(b"changed while the graft was being prepared")
    with pytest.raises(g.Refused, match="target changed while the graft was being prepared"):
        g._require_same_target(target, expected)
    target.unlink()
    with pytest.raises(g.Refused, match="target changed while the graft was being prepared"):
        g._require_same_target(target, expected)


# ---------------------------------------------------------------------------
# graft rollback — _unfinished dead-graft cleanup
# ---------------------------------------------------------------------------

def test_unfinished_matches_the_target_tmp_names_literally(tmp_path):
    target = tmp_path / "model[Q8_0].gguf"
    target.write_bytes(b"old")
    dead = tmp_path / ".model[Q8_0].gguf.graft-7.tmp"
    dead_receipt = tmp_path / ".model[Q8_0].gguf.graft.json.3.tmp"
    dead.write_bytes(b"x")
    dead_receipt.write_bytes(b"x")
    # a name the brackets would match as a glob character class must NOT match
    (tmp_path / ".modelQ8_0.gguf.graft-8.tmp").write_bytes(b"x")
    (tmp_path / "unrelated.tmp").write_bytes(b"x")
    found = g._unfinished(target)
    assert found == [dead, dead_receipt]


# ---------------------------------------------------------------------------
# graft refusals — _refuse_other_base / _refuse_overwrite / _regions
# ---------------------------------------------------------------------------

_SHA = "a" * 64
_OTHER = "b" * 64


def _manifest(**kw):
    base = {"size": 100, "sha256": _SHA}
    result = {"size": 100, "sha256": _OTHER}
    tensors = [{"name": "blk.40.attn_q.weight", "type": "F32", "shape": [4, 4],
                "n_bytes": 32, "offset": 40, "old_sha256": _SHA, "new_sha256": _OTHER}]
    return {"schema": g.SCHEMA, "base": base, "result": result, "tensors": tensors, **kw}


def test_refuse_other_base_names_a_different_file():
    g._refuse_other_base(Path("m.gguf"), _SHA, _manifest())  # same base: quiet
    with pytest.raises(g.Refused, match="is not the file this patch was made from"):
        g._refuse_other_base(Path("m.gguf"), _OTHER, _manifest())


def test_refuse_overwrite_catches_out_and_its_json_sidecar(tmp_path):
    old, new = tmp_path / "old.gguf", tmp_path / "new.gguf"
    old.write_bytes(b"o")
    new.write_bytes(b"n")
    g._refuse_overwrite(tmp_path / "patch.gguf", old, new)  # no collision
    with pytest.raises(g.BadInput, match="which the patch is made from"):
        g._refuse_overwrite(old, old, new)  # --out IS an input
    alias = tmp_path / "patch.gguf.json"
    alias.write_bytes(b"{}")
    (tmp_path / "patch.gguf").unlink(missing_ok=True)
    with pytest.raises(g.BadInput, match="which the patch is made from"):
        g._refuse_overwrite(alias.with_suffix(""), alias, new)


def _gguf(size, tensors):
    return g.Gguf(path=Path("m.gguf"), size=size, data_offset=0, arch="qwen3",
                  manifest_text=None, tensors=tensors)


def test_regions_segments_header_tensors_padding_and_tail():
    tensors = [{"name": "blk.40.a", "offset": 10, "n_bytes": 5},
               {"name": "blk.40.b", "offset": 20, "n_bytes": 5}]
    regions = list(g._regions(_gguf(30, tensors)))
    assert regions[0][:3] == (0, 10, "the header")
    assert regions[1][:3] == (10, 5, "blk.40.a")
    assert regions[2][:3] == (15, 5, "the padding before blk.40.b")
    assert regions[3][:3] == (20, 5, "blk.40.b")
    assert regions[4][:3] == (25, 5, "the bytes after the last tensor")


def test_patch_plan_orders_by_target_offset_and_refuses_overlap(monkeypatch):
    manifest = _manifest(tensors=[
        {"name": "blk.40.b", "type": "F32", "shape": [1], "n_bytes": 4,
         "offset": 50, "old_sha256": _SHA, "new_sha256": _OTHER},
        {"name": "blk.40.a", "type": "F32", "shape": [1], "n_bytes": 4,
         "offset": 40, "old_sha256": _SHA, "new_sha256": _OTHER}])
    monkeypatch.setattr(g, "read_gguf", lambda p: _gguf(0, [
        {"name": "blk.40.b", "type": "F32", "shape": [1], "n_bytes": 4, "offset": 200},
        {"name": "blk.40.a", "type": "F32", "shape": [1], "n_bytes": 4, "offset": 100}]))
    monkeypatch.setattr(g, "hash_range", lambda *a: _OTHER)
    plan = g._patch_plan(manifest, Path("patch.gguf"))
    assert plan == [(40, 4, 100, "blk.40.a"), (50, 4, 200, "blk.40.b")]


def test_patch_plan_refuses_a_missing_damaged_or_overlapping_tensor(monkeypatch):
    manifest = _manifest()
    monkeypatch.setattr(g, "read_gguf", lambda p: _gguf(0, []))
    with pytest.raises(g.Refused, match="has no tensor blk.40.attn_q.weight"):
        g._patch_plan(manifest, Path("patch.gguf"))
    monkeypatch.setattr(g, "read_gguf", lambda p: _gguf(0, [
        {"name": "blk.40.attn_q.weight", "type": "F32", "shape": [4, 4], "n_bytes": 32, "offset": 8}]))
    monkeypatch.setattr(g, "hash_range", lambda *a: "c" * 64)
    with pytest.raises(g.Refused, match="the patch is damaged"):
        g._patch_plan(manifest, Path("patch.gguf"))
    monkeypatch.setattr(g, "hash_range", lambda *a: _OTHER)
    manifest_overlap = _manifest(tensors=[
        {"name": "blk.40.a", "type": "F32", "shape": [1], "n_bytes": 30,
         "offset": 40, "old_sha256": _SHA, "new_sha256": _OTHER},
        {"name": "blk.40.b", "type": "F32", "shape": [1], "n_bytes": 4,
         "offset": 60, "old_sha256": _SHA, "new_sha256": _OTHER}])
    monkeypatch.setattr(g, "read_gguf", lambda p: _gguf(0, [
        {"name": "blk.40.a", "type": "F32", "shape": [1], "n_bytes": 30, "offset": 1},
        {"name": "blk.40.b", "type": "F32", "shape": [1], "n_bytes": 4, "offset": 40}]))
    with pytest.raises(g.BadInput, match="overlaps"):
        g._patch_plan(manifest_overlap, Path("patch.gguf"))


# ---------------------------------------------------------------------------
# validate_manifest / release_state / parse_cutoff / select
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("break_manifest", [
    lambda m: m.update(schema="other"),
    lambda m: m["base"].update(size=-1),
    lambda m: m["result"].update(size=101),
    lambda m: m.update(tensors=[]),
    lambda m: m["tensors"][0].update(offset=99),  # offset + n_bytes past the end
    lambda m: m["tensors"].append(dict(m["tensors"][0])),  # listed twice
    lambda m: [m["tensors"][0].update(new_sha256=m["tensors"][0]["old_sha256"])],
    lambda m: m["result"].update(sha256=m["base"]["sha256"]),
])
def test_validate_manifest_refuses_malformed_entries(break_manifest):
    manifest = _manifest()
    break_manifest(manifest)
    with pytest.raises(g.BadInput, match="not a graft manifest"):
        g.validate_manifest(manifest, "mem")


def test_validate_manifest_accepts_a_well_formed_patch():
    manifest = _manifest()
    assert g.validate_manifest(manifest, "mem") is manifest


def test_release_state_triage_by_whole_file_hash(monkeypatch):
    release = {"repo": "o/r", "files": [
        {"path": "model.gguf", "old_sha256": "o" * 64, "new_sha256": "n" * 64},
        {"path": "twin.gguf", "old_sha256": _SHA, "new_sha256": _SHA}]}
    monkeypatch.setattr(g, "hash_file", lambda p: "n" * 64)
    assert g.release_state(Path("x"), release)[0] == "post"
    monkeypatch.setattr(g, "hash_file", lambda p: _SHA)
    state, why = g.release_state(Path("x"), release)
    assert state == "post" and "did not change" in why  # twin.gguf is unchanged by the update
    monkeypatch.setattr(g, "hash_file", lambda p: "o" * 64)
    assert g.release_state(Path("x"), release)[0] == "pre"
    monkeypatch.setattr(g, "hash_file", lambda p: "z" * 64)
    assert g.release_state(Path("x"), release)[0] == "unknown"


def test_parse_cutoff_dates_and_times():
    assert g.parse_cutoff("2026-12-07") == datetime.datetime(
        2026, 12, 7, tzinfo=datetime.timezone.utc).timestamp()
    assert g.parse_cutoff("2026-12-07T18:30:00Z") == datetime.datetime(
        2026, 12, 7, 18, 30, tzinfo=datetime.timezone.utc).timestamp()
    with pytest.raises(g.BadInput, match="not a date"):
        g.parse_cutoff("tuesday")


def test_select_matches_the_default_blk40_pattern():
    tensors = [{"name": "blk.40.attn_q.weight"}, {"name": "blk.39.attn_q.weight"},
               {"name": "blk.40.ffn_down.weight"}, {"name": "output.weight"}]
    picked = g.select(tensors, g.DEFAULT_SELECT)
    assert [t["name"] for t in picked] == ["blk.40.attn_q.weight", "blk.40.ffn_down.weight"]
