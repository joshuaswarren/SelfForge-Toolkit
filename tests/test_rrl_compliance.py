"""Tests for scripts/rrl_compliance.py: the June 9 Researcher Reciprocity
License v1.0 bundler for published datasets (RRL LICENSE) and Apache-2.0
SelfForge weight releases (Apache LICENSE + Attachment-A flow-down).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import rrl_compliance as rc


def _bundle(tmp_path, artifact="weights", sources=("kernelbook",)):
    out = tmp_path / artifact
    rc.main(["bundle", "--out", str(out), "--artifact", artifact,
             "--name", "SelfForge-Test",
             *[a for s in sources for a in ("--source", s)],
             "--changed", "subset + flat-pair projection"])
    return out


# ---------- bundle ----------

def test_weights_bundle_files(tmp_path):
    out = _bundle(tmp_path, "weights")
    for f in ("NOTICE", "LICENSE", "LICENSE-RRL.txt",
              "ATTACHMENT-A.txt", "CITATIONS.bib", "COMPLIANCE.md"):
        assert (out / f).is_file(), f


def test_dataset_bundle_files(tmp_path):
    out = _bundle(tmp_path, "dataset")
    for f in ("NOTICE", "LICENSE", "LICENSE-RRL.txt",
              "ATTACHMENT-A.txt", "CITATIONS.bib", "COMPLIANCE.md"):
        assert (out / f).is_file(), f
    assert "Reciprocity" in (out / "LICENSE").read_text()


def test_weights_license_is_apache_plus_flowdown(tmp_path):
    out = _bundle(tmp_path, "weights")
    assert "Apache License" in (out / "LICENSE").read_text()
    notice = (out / "NOTICE").read_text()
    assert "Covered Model" in notice and "Attachment A" in notice
    assert "GPU Mode" in notice  # §4.3 attribution
    assert "huggingface.co/datasets/GPUMODE" in notice  # license link


def test_attachment_a_is_verbatim_flowdown(tmp_path):
    out = _bundle(tmp_path, "weights")
    a = (out / "ATTACHMENT-A.txt").read_text()
    for needle in ("Authorized Researchers", "Ordinary Users",
                   "generating outputs", "evaluating, auditing, red-teaming",
                   "materially equal terms"):
        assert needle in a
    rrl = (out / "LICENSE-RRL.txt").read_text()
    assert "June 9 Researcher Reciprocity License" in rrl
    assert "Attachment A" in rrl


def test_citations_cover_all_sources(tmp_path):
    out = _bundle(tmp_path, "weights",
                  sources=("kernelbook", "kernelbot-data"))
    bib = (out / "CITATIONS.bib").read_text()
    assert "kernelbook2025" in bib and "kernelbot2025" in bib


def test_changed_notice_present_when_given(tmp_path):
    out = _bundle(tmp_path, "weights")
    assert "subset + flat-pair projection" in (out / "NOTICE").read_text()


def test_rrl_text_file_in_repo_is_full_license():
    text = rc.RRL_TEXT.read_text()
    assert text.startswith("June 9 Researcher Reciprocity License")
    assert "Attachment A" in text
    assert len(text) > 5000  # not a stub


# ---------- check ----------

def test_check_passes_own_bundle(tmp_path):
    for artifact in ("weights", "dataset"):
        out = _bundle(tmp_path, artifact,
                      sources=("kernelbook", "kernelbot-data"))
        rc_check = rc.main(["check", str(out), "--artifact", artifact,
                            "--source", "kernelbook",
                            "--source", "kernelbot-data"])
        assert rc_check == 0, artifact


def test_check_fails_missing_file(tmp_path):
    out = _bundle(tmp_path, "weights")
    (out / "ATTACHMENT-A.txt").unlink()
    assert rc.main(["check", str(out), "--artifact", "weights"]) == 1


def test_check_fails_gutted_notice(tmp_path):
    out = _bundle(tmp_path, "weights")
    (out / "NOTICE").write_text("empty notice\n")
    assert rc.main(["check", str(out), "--artifact", "weights"]) == 1


def test_check_fails_empty_dir(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    assert rc.main(["check", str(d), "--artifact", "dataset"]) == 1
