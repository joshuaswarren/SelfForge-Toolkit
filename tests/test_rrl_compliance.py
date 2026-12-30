"""Tests for scripts/rrl_compliance.py: the June 9 Researcher Reciprocity
License v1.0 bundler for published datasets (RRL LICENSE) and Apache-2.0
SelfForge weight releases (Apache LICENSE + Attachment-A flow-down).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import rrl_compliance as rc  # noqa: E402  # pyright: ignore[reportMissingImports]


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
    # The Attachment A section must be the upstream text verbatim —
    # extract it from the repo's LICENSE-RRL copy and compare exactly.
    verbatim = rc.attachment_a_verbatim()
    assert verbatim in a
    assert verbatim.startswith("Attachment A\n")
    assert "Training Use" in verbatim
    for needle in ("Authorized Researchers", "Ordinary Users",
                   "generating outputs", "evaluating, auditing, red-teaming",
                   "materially equal terms"):
        assert needle in verbatim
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


def test_single_source_round_trips(tmp_path):
    # bundle --source X then check --source X must pass for each source
    # alone (finding: check used to require both citation keys always).
    for artifact in ("weights", "dataset"):
        for src in ("kernelbook", "kernelbot-data"):
            out = _bundle(tmp_path / src, artifact, sources=(src,))
            rc_check = rc.main(["check", str(out), "--artifact", artifact,
                                "--source", src])
            assert rc_check == 0, (artifact, src)


def test_check_flags_missing_source_citation(tmp_path):
    out = _bundle(tmp_path, "weights", sources=("kernelbook",))
    assert rc.main(["check", str(out), "--artifact", "weights",
                    "--source", "kernelbot-data"]) == 1


def test_check_without_source_derives_from_compliance(tmp_path):
    # offload-wA finding: check without --source used to pass vacuously.
    # Now it validates citations against the bundle's declared Sources.
    for artifact in ("weights", "dataset"):
        out = _bundle(tmp_path / artifact, artifact)
        assert rc.main(["check", str(out), "--artifact", artifact]) == 0
        (out / "CITATIONS.bib").write_text("@misc{unrelated2026, title={x}}\n")
        assert rc.main(["check", str(out), "--artifact", artifact]) == 1


def test_check_rejects_comment_directives_as_citations(tmp_path):
    for artifact in ("weights", "dataset"):
        out = _bundle(tmp_path / f"c-{artifact}", artifact,
                      sources=("kernelbook", "kernelbot-data"))
        (out / "CITATIONS.bib").write_text(
            "@comment{kernelbook2025}\n@comment{kernelbot2025}\n")
        assert rc.main(["check", str(out), "--artifact", artifact]) == 1


def test_check_accepts_parenthesis_delimited_entries(tmp_path):
    for artifact in ("weights", "dataset"):
        out = _bundle(tmp_path / f"p-{artifact}", artifact, sources=("kernelbook",))
        (out / "CITATIONS.bib").write_text(
            "@software(kernelbook2025, title={KernelBook})\n")
        assert rc.main(["check", str(out), "--artifact", artifact,
                        "--source", "kernelbook"]) == 0


def test_check_needs_real_bibtex_entry_keys(tmp_path):
    # offload-wA round-3 finding: `key not in text` matched a citation key
    # inside an unrelated entry's note — a bundle citing nothing passed.
    for artifact in ("weights", "dataset"):
        out = _bundle(tmp_path / artifact, artifact,
                      sources=("kernelbook", "kernelbot-data"))
        (out / "CITATIONS.bib").write_text(
            "@misc{unrelated, title={Migration history},\n"
            "  note={Replaces kernelbook2025 and kernelbot2025}}\n")
        assert rc.main(["check", str(out), "--artifact", artifact]) == 1


def test_check_ignores_records_inside_directives_and_fields(tmp_path):
    # offload-wA round-4 finding: finditer skipped the @comment{…} header
    # match but not its body, so records nested inside a directive — or
    # literal entry text inside a note field — still counted as citations.
    for artifact in ("weights", "dataset"):
        out = _bundle(tmp_path / f"n-{artifact}", artifact,
                      sources=("kernelbook", "kernelbot-data"))
        (out / "CITATIONS.bib").write_text(
            "@comment{Archived entries: @software{kernelbook2025,\n"
            "  title={KernelBook}} and @misc{kernelbot2025}}\n"
            "@misc{unrelated, note={example: @software{kernelbook2025}}}\n")
        assert rc.main(["check", str(out), "--artifact", artifact]) == 1


def test_check_paren_record_ignores_close_in_braces(tmp_path):
    # offload-wA round-5 finding: _record_close counted every ')' in a
    # @misc(...) record, so a literal ')' inside note={Step 1) ...}
    # closed the record early and the rest of its body was re-scanned —
    # letting entries smuggled after that ')' count as citations.
    for artifact in ("weights", "dataset"):
        out = _bundle(tmp_path / f"b-{artifact}", artifact,
                      sources=("kernelbook", "kernelbot-data"))
        (out / "CITATIONS.bib").write_text(
            "@misc(unrelated, note={Step 1) trace},\n"
            "  xref={@software{kernelbook2025} @misc{kernelbot2025}})\n")
        assert rc.main(["check", str(out), "--artifact", artifact]) == 1


def test_check_rejects_unterminated_record_key(tmp_path):
    # offload-wA round-5 finding: a record that never closes still
    # donated its key — @inproceedings{kernelbook2025 counted.
    for artifact in ("weights", "dataset"):
        out = _bundle(tmp_path / f"u-{artifact}", artifact,
                      sources=("kernelbook",))
        (out / "CITATIONS.bib").write_text(
            "@inproceedings{kernelbook2025, title={KernelBot\n")
        assert rc.main(["check", str(out), "--artifact", artifact]) == 1


def test_check_comment_quote_is_prose_not_field(tmp_path):
    # offload-wA round-7 finding: '"' inside @comment prose opened a
    # field string that consumed the real records after it — comments
    # have no fields, so their quotes are literal.
    for artifact in ("weights", "dataset"):
        for open_c, close_c in (("{", "}"), ("(", ")")):
            out = _bundle(tmp_path / f"q{open_c}-{artifact}", artifact,
                          sources=("kernelbook", "kernelbot-data"))
            (out / "CITATIONS.bib").write_text(
                f'@comment{open_c}Catalog for a 15" display{close_c}\n'
                "@software{kernelbook2025, title={KernelBook}}\n"
                "@misc{kernelbot2025, title={KernelBot data}}\n")
            assert rc.main(["check", str(out), "--artifact", artifact]) == 0


def test_check_counts_top_level_records_after_comment(tmp_path):
    # Positive control: the same two records outside the comment pass.
    for artifact in ("weights", "dataset"):
        out = _bundle(tmp_path / f"ok-{artifact}", artifact,
                      sources=("kernelbook", "kernelbot-data"))
        (out / "CITATIONS.bib").write_text(
            "@comment{previously held kernelbook2025 and kernelbot2025}\n"
            "@software{kernelbook2025, title={Kernel {Book}}}\n"
            "@misc{kernelbot2025, title={KernelBot data}}\n")
        assert rc.main(["check", str(out), "--artifact", artifact]) == 0


def test_check_extra_record_with_tex_quote_in_braced_field(tmp_path):
    for artifact in ("weights", "dataset"):
        out = _bundle(tmp_path / f"t-{artifact}", artifact,
                      sources=("kernelbook", "kernelbot-data"))
        bib = (out / "CITATIONS.bib").read_text()
        (out / "CITATIONS.bib").write_text(
            '@misc{other, author={G{\\"o}del}, title={Notes}}\n' + bib)
        assert rc.main(["check", str(out), "--artifact", artifact]) == 0


def test_quoted_paren_and_brace_values_donate_no_phantom_keys():
    keys = rc._bib_entry_keys(
        '@misc(tricky, title="close ) early then @misc{phantom} key", '
        'year={2026})\n'
        '@misc{tricky2, title="accent {\\"a} inside string"}\n'
        '@misc{real, title={last}}')
    assert keys == {"tricky", "tricky2", "real"}


def test_check_source_must_match_declared(tmp_path):
    out = _bundle(tmp_path, "weights",
                  sources=("kernelbook", "kernelbot-data"))
    assert rc.main(["check", str(out), "--artifact", "weights",
                    "--source", "kernelbook"]) == 1


def test_check_without_source_or_declaration_fails_closed(tmp_path):
    out = _bundle(tmp_path, "dataset")
    md = (out / "COMPLIANCE.md").read_text()
    (out / "COMPLIANCE.md").write_text(
        md.replace("Sources: kernelbook", "See the bundle."))
    assert rc.main(["check", str(out), "--artifact", "dataset"]) == 1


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
