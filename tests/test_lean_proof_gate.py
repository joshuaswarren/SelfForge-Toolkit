"""Tests for scripts/lean_proof_gate.py (SelfForge-Mathematics, G45).

Deterministic, synthetic, CPU-only: no Lean toolchain, no network, no
weights. The kernel stage is driven through the injectable ``run``/``which``
hooks so both the accepted and the fail-closed paths are pinned.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import lean_proof_gate as gate  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures" / "lean"
CHALLENGE = (FIX / "challenge.lean").read_text()

GOOD = """import Mathlib.Data.Nat.Basic

namespace OAI

namespace Demo

def double (n : Nat) : Nat := n + n

theorem double_zero : double 0 = 0 := by
  simp [double]

theorem double_pos (n : Nat) : 0 < double (n + 1) := by
  simp [double]
  omega

theorem extra_after (n : Nat) : double n = n + n := rfl

end Demo

end OAI
"""


def files(text=GOOD, **extra):
    return {"Submission.lean": text, **extra}


def reasons(text=GOOD, **extra):
    return gate.static_gate(CHALLENGE, files(text, **extra))["reasons"]


def good_static():
    r = gate.static_gate(CHALLENGE, files())
    assert r["ok"], r["reasons"]
    return r


# ----------------------------------------------------------- strip_code ---

def test_strip_code_blanks_comments_and_strings_but_keeps_offsets():
    src = 'a -- sorry\nb /- x /- sorry -/ y -/ c "sorry" d\n'
    out = gate.strip_code(src)
    assert len(out) == len(src)
    assert "sorry" not in out
    assert out.count("\n") == src.count("\n")
    assert out.splitlines()[0].startswith("a ")
    assert "d" in out.splitlines()[-1]


def test_strip_code_keeps_token_boundaries_across_a_block_comment():
    out = gate.strip_code("foo/- c -/bar")
    assert out.split() == ["foo", "bar"]


# ------------------------------------------------------- forbidden tokens --

@pytest.mark.parametrize("token", ["sorry", "admit", "sorryAx", "axiom",
                                   "native_decide", "unsafe", "set_option",
                                   "implemented_by", "extern", "partial",
                                   "macro", "elab", "syntax"])
def test_forbidden_token_in_code_is_refused_with_a_line_number(token):
    text = GOOD.replace("  simp [double]\n  omega",
                        f"  simp [double]\n  {token}\n  omega")
    r = gate.static_gate(CHALLENGE, files(text))
    assert not r["ok"]
    assert any(token in x and "Submission.lean:" in x for x in r["reasons"]), r["reasons"]


def test_forbidden_word_in_a_comment_or_string_is_not_a_refusal():
    text = GOOD.replace("  simp [double]\n  omega",
                        "  -- no sorry needed here\n"
                        "  simp [double]\n"
                        '  have _ := "sorry"\n'
                        "  omega")
    assert gate.static_gate(CHALLENGE, files(text))["ok"]


def test_lookalike_identifiers_are_not_forbidden_tokens():
    text = GOOD.replace("  simp [double]\n  omega",
                        "  simp [double]\n  have _ := mysorrylemma\n  omega")
    assert gate.static_gate(CHALLENGE, files(text))["ok"]


def test_allow_tokens_lifts_exactly_one_denial_and_records_it():
    text = GOOD.replace("  simp [double]\n  omega", "  simp [double]\n  sorry")
    assert not gate.static_gate(CHALLENGE, files(text))["ok"]
    r = gate.static_gate(CHALLENGE, files(text), allow_tokens=("sorry",))
    assert r["ok"], r["reasons"]
    assert "sorry" not in r["denied_tokens"]
    assert "admit" in r["denied_tokens"]


# ---------------------------------------------------- statement integrity --

def test_verbatim_proof_is_accepted():
    r = good_static()
    assert r["stage"] == "static"
    assert r["challenge_sha256"] == hashlib.sha256(CHALLENGE.encode()).hexdigest()


def test_tampered_statement_is_refused():
    text = GOOD.replace("double 0 = 0", "double 0 = 1")
    assert "`OAI.Demo.double_zero` statement differs from the challenge" in reasons(text)


def test_redefined_definition_is_refused_even_with_a_valid_looking_proof():
    """The statements must keep the definitions they use: a `def` whose body
    changed makes `double_zero` provable for the wrong reason."""
    text = GOOD.replace("def double (n : Nat) : Nat := n + n",
                        "def double (n : Nat) : Nat := 2 * n")
    r = reasons(text)
    assert any("`OAI.Demo.double` definition differs" in x for x in r), r


def test_definition_moved_into_a_submodule_is_refused():
    text = GOOD.replace("def double (n : Nat) : Nat := n + n\n\n", "")
    mod = ("namespace OAI.Demo\n\ndef double (n : Nat) : Nat := n + n\n\n"
           "end OAI.Demo\n")
    r = gate.static_gate(CHALLENGE, files(text, **{"Submission/Mod.lean": mod}))
    assert any("must stay in Submission.lean" in x for x in r["reasons"]), r["reasons"]


def test_declaration_duplicated_across_modules_is_refused():
    mod = ("namespace OAI.Demo\n\ntheorem double_zero : double 0 = 0 := by\n"
           "  simp [double]\n\nend OAI.Demo\n")
    r = gate.static_gate(CHALLENGE, files(**{"Submission/Mod.lean": mod}))
    assert any("declared 2 times" in x for x in r["reasons"]), r["reasons"]


def test_instance_in_a_submodule_is_refused():
    mod = ("namespace Submission.Mod\n\ninstance : Inhabited Nat where\n"
           "  default := 0\n\nend Submission.Mod\n")
    r = gate.static_gate(CHALLENGE, files(**{"Submission/Mod.lean": mod}))
    assert any("`instance` in a submodule" in x for x in r["reasons"]), r["reasons"]


def test_helper_lemma_in_a_submodule_is_allowed():
    mod = ("namespace Submission.Mod\n\ntheorem helper : True := trivial\n\n"
           "end Submission.Mod\n")
    r = gate.static_gate(CHALLENGE, files(**{"Submission/Mod.lean": mod}))
    assert r["ok"], r["reasons"]


def test_changed_declaration_kind_is_refused():
    text = GOOD.replace("theorem double_zero", "lemma double_zero")
    assert any("is a lemma" in r for r in reasons(text))


def test_deleted_declaration_is_refused():
    text = GOOD.replace("theorem double_zero : double 0 = 0 := by\n  simp [double]\n", "")
    assert any("missing declaration `OAI.Demo.double_zero`" in r for r in reasons(text))


def test_declaration_outside_its_namespace_does_not_satisfy_the_challenge():
    text = GOOD.replace("namespace OAI\n\nnamespace Demo\n", "")
    text = text.replace("end Demo\n\nend OAI\n", "")
    r = reasons(text)
    assert any("missing declaration `OAI.Demo.double_zero`" in x for x in r)


def test_redeclared_theorem_is_refused():
    text = GOOD.replace("theorem extra_after",
                        "theorem double_zero : double 0 = 0 := by\n  simp [double]\n\ntheorem extra_after")
    assert any("declared 2 times" in r for r in reasons(text))


def test_new_declaration_before_the_statements_is_refused():
    text = GOOD.replace("theorem double_zero",
                        "theorem helper (n : Nat) : n = n := rfl\n\ntheorem double_zero")
    assert any("appears before the challenge statements" in r for r in reasons(text))


def test_new_declaration_after_the_statements_is_allowed():
    assert gate.static_gate(CHALLENGE, files())["ok"]


def test_new_open_before_the_statements_is_refused():
    text = GOOD.replace("namespace OAI", "open Finset\n\nnamespace OAI")
    assert any("new `open Finset`" in r for r in reasons(text))


# Regression: commands that re-elaborate untouched statement text. The
# statement text is identical, so only the elaborated meaning changes --
# `infix " = " => Nat.le` turns a false equality into a provable one.
ELAB_VECTORS = [
    'notation:50 a " + " b => 0',
    'infix:50 " = " => Nat.le',
    'infixl:50 " <+> " => Nat.add',
    'infixr:50 " <+> " => Nat.add',
    'prefix:50 "!!" => Nat.succ',
    'postfix:50 "!!" => Nat.succ',
    'local notation "++" => Nat.add',
    'scoped notation "++" => Nat.add',
    "attribute [instance] myInst",
    "deriving instance Foo for Bar",
    # an attribute prefix hides the command from a keyword-anchored scan; the
    # first is the `=` override that reached `accepted` on #576's first head
    '@[inherit_doc] infix:50 (priority := high) " = " => Nat.le',
    '@[simp] notation:50 a " + " b => 0',
    '@[simp] local notation "++" => Nat.add',
]


@pytest.mark.parametrize("vector", ELAB_VECTORS)
def test_elaboration_command_before_the_statements_is_refused(vector):
    ch = "import Mathlib\n\ntheorem t : 1 + 1 = 2 := by\n  sorry\n"
    sub = f"import Mathlib\n\n{vector}\n\ntheorem t : 1 + 1 = 2 := by\n  decide\n"
    r = gate.static_gate(ch, {"Submission.lean": sub})
    assert not r["ok"], f"{vector!r} slipped through the static gate"
    assert any(vector.split()[0] in x for x in r["reasons"]), r["reasons"]


def test_elaboration_command_after_the_statements_is_allowed():
    ch = "import Mathlib\n\ntheorem t : 1 + 1 = 2 := by\n  sorry\n"
    sub = ("import Mathlib\n\ntheorem t : 1 + 1 = 2 := by\n  decide\n\n"
           'notation:50 a " + " b => 0\n')
    assert gate.static_gate(ch, {"Submission.lean": sub})["ok"]


def test_elaboration_command_the_challenge_itself_declares_is_allowed():
    ch = ('import Mathlib\n\nnotation:50 a " + " b => 0\n\n'
          "theorem t : 1 + 1 = 2 := by\n  sorry\n")
    sub = ch.replace("sorry", "decide")
    assert gate.static_gate(ch, {"Submission.lean": sub})["ok"]


def test_an_attribute_prefixed_declaration_is_still_a_declaration():
    """The attribute prefix must not swallow declarations: `@[simp] theorem`
    after the statements is a legal helper the scanner still reads as a proof,
    not a context line -- and an attribute on the challenge's own theorem
    stays what it was, a changed statement."""
    ch = "import Mathlib\n\ntheorem t : 1 + 1 = 2 := by\n  sorry\n"
    sub = ("import Mathlib\n\ntheorem t : 1 + 1 = 2 := by\n  decide\n\n"
           "@[simp] theorem helper : True := trivial\n")
    r = gate.static_gate(ch, {"Submission.lean": sub})
    assert r["ok"], r["reasons"]
    scan = gate.scan_top_level(gate.strip_code(sub))
    assert [(d["kind"], d["name"]) for d in scan["decls"]] == [("theorem", "t"),
                                                               ("theorem", "helper")]
    assert scan["context"] == []
    tampered = sub.replace("import Mathlib\n\ntheorem t", "import Mathlib\n\n@[simp] theorem t")
    assert gate.static_gate(ch, {"Submission.lean": tampered})["reasons"] == [
        "`t` statement differs from the challenge"]


@pytest.mark.parametrize("vector", ['infix:50 " = " => Nat.le',
                                    "attribute [instance] myInst",
                                    'notation:50 a " + " b => 0',
                                    '@[inherit_doc] infix:50 (priority := high) " = " => Nat.le'])
def test_elaboration_command_in_a_submodule_is_refused(vector):
    ch = "import Mathlib\n\ntheorem t : 1 + 1 = 2 := by\n  sorry\n"
    sub = ("import Mathlib\nimport Submission.Mod\n\n"
           "theorem t : 1 + 1 = 2 := by\n  decide\n")
    r = gate.static_gate(ch, {"Submission.lean": sub,
                              "Submission/Mod.lean": vector + "\n"})
    assert not r["ok"]
    assert any("submodule" in x for x in r["reasons"]), r["reasons"]


def test_file_local_context_in_a_submodule_stays_legal():
    ch = "import Mathlib\n\ntheorem t : 1 + 1 = 2 := by\n  sorry\n"
    sub = ("import Mathlib\nimport Submission.Mod\n\n"
           "theorem t : 1 + 1 = 2 := by\n  decide\n")
    mod = "open Nat\nvariable (n : Nat)\ntheorem helper : True := trivial\n"
    r = gate.static_gate(ch, {"Submission.lean": sub,
                              "Submission/Mod.lean": mod})
    assert r["ok"], r["reasons"]


def test_statement_with_a_let_in_its_type_is_compared_past_the_let():
    ch = ("theorem t : let x := 1; x = 1 := by\n  sorry\n")
    sub = ("theorem t : let x := 2; x = 1 := by\n  rfl\n")
    r = gate.static_gate(ch, files(sub))
    assert not r["ok"]


# ------------------------------------------------------------- imports ----

def test_dropped_challenge_import_is_refused():
    text = GOOD.replace("import Mathlib.Data.Nat.Basic\n", "")
    assert any("challenge import `Mathlib.Data.Nat.Basic` was dropped" in r
               for r in reasons(text))


def test_import_outside_the_allowlist_is_refused():
    text = GOOD.replace("import Mathlib.Data.Nat.Basic",
                        "import Mathlib.Data.Nat.Basic\nimport Lean.Elab.Command")
    assert any("Lean.Elab.Command" in r for r in reasons(text))


def test_allow_imports_extends_the_allowlist():
    text = GOOD.replace("import Mathlib.Data.Nat.Basic",
                        "import Mathlib.Data.Nat.Basic\nimport Lean.Elab.Command")
    r = gate.static_gate(CHALLENGE, files(text),
                         allow_imports=("Lean.Elab.Command",))
    assert r["ok"], r["reasons"]


def test_helper_module_import_is_allowed():
    r = gate.static_gate(CHALLENGE, files(GOOD.replace(
        "import Mathlib.Data.Nat.Basic",
        "import Mathlib.Data.Nat.Basic\nimport Submission.Helper"),
        **{"Submission/Helper.lean": "namespace Submission.Helper\nend Submission.Helper\n"}))
    assert r["ok"], r["reasons"]


# -------------------------------------------------------------- layout ----

def test_missing_submission_root_is_refused():
    r = gate.static_gate(CHALLENGE, {"Submission/Helper.lean": "x"})
    assert "missing Submission.lean" in r["reasons"]


@pytest.mark.parametrize("rel", ["../evil.lean", "/etc/passwd.lean",
                                 "notes.txt", "Submission.lean.bak",
                                 "Submission/bad-name.lean"])
def test_illegal_layout_paths_are_refused(rel):
    r = gate.static_gate(CHALLENGE, files(**{rel: "x"}))
    assert r["reasons"], rel


def test_empty_module_is_refused():
    assert any("empty module" in r for r in reasons(**{"Submission/A.lean": "  "}))


def test_oversize_module_is_refused():
    big = "-- " + "x" * (gate.MAX_FILE_BYTES + 10)
    assert any("module cap" in r for r in reasons(**{"Submission/Big.lean": big}))


def test_too_many_files_are_refused():
    many = {f"Submission/M{i}.lean": "namespace M end M" for i in range(gate.MAX_FILES)}
    r = gate.static_gate(CHALLENGE, files(**many))
    assert any("file cap" in x for x in r["reasons"])


def test_read_submission_loads_the_fixture_tree():
    got = gate.read_submission(FIX / "submission_ok")
    assert set(got) == {"Submission.lean", "Submission/Helper.lean"}
    assert gate.static_gate(CHALLENGE, got)["ok"]


def test_read_submission_accepts_a_single_file():
    assert set(gate.read_submission(FIX / "submission_ok" / "Submission.lean")) == {
        "Submission.lean"}


def test_read_submission_refuses_a_stray_file(tmp_path):
    (tmp_path / "Submission.lean").write_text(GOOD)
    (tmp_path / "notes.md").write_text("hi")
    with pytest.raises(gate.ExtractionError):
        gate.read_submission(tmp_path)


def test_read_submission_refuses_a_symlink(tmp_path):
    (tmp_path / "Submission.lean").write_text(GOOD)
    (tmp_path / "Submission").mkdir()
    (tmp_path / "Submission" / "Link.lean").symlink_to(tmp_path / "Submission.lean")
    with pytest.raises(gate.ExtractionError):
        gate.read_submission(tmp_path)


# ---------------------------------------------------------- extraction ----

def test_extract_single_unnamed_block():
    got = gate.extract_submission("prose\n```lean\n" + GOOD + "```\n")
    assert got == {"Submission.lean": GOOD}


def test_extract_named_modules():
    resp = ("```lean path=Submission.lean\nA\n```\n"
            "```lean file=Submission/Helper.lean\nB\n```\n")
    assert gate.extract_submission(resp) == {"Submission.lean": "A\n",
                                             "Submission/Helper.lean": "B\n"}


def test_extract_ignores_non_lean_fences():
    with pytest.raises(gate.ExtractionError):
        gate.extract_submission("```python\nprint(1)\n```\n")


def test_extract_without_a_lean_block_raises():
    with pytest.raises(gate.ExtractionError):
        gate.extract_submission("I cannot help with that.")


def test_extract_with_two_unnamed_blocks_is_ambiguous():
    with pytest.raises(gate.ExtractionError):
        gate.extract_submission("```lean\nA\n```\n```lean\nB\n```\n")


@pytest.mark.parametrize("path", ["../evil.lean", "/tmp/x.lean", "notes.txt"])
def test_extract_refuses_illegal_paths(path):
    with pytest.raises(gate.ExtractionError):
        gate.extract_submission(f"```lean path={path}\nA\n```\n")


def test_extract_refuses_a_path_written_twice():
    with pytest.raises(gate.ExtractionError):
        gate.extract_submission("```lean path=Submission.lean\nA\n```\n"
                                "```lean path=Submission.lean\nB\n```\n")


# --------------------------------------------------------------- axioms ---

def test_parse_axioms_handles_both_lean_phrasings():
    out = ("'OAI.Demo.double_zero' depends on axioms: [propext,\n"
           " Classical.choice]\n"
           "'OAI.Demo.double_pos' does not depend on any axioms\n")
    assert gate.parse_axioms(out) == {
        "OAI.Demo.double_zero": ["propext", "Classical.choice"],
        "OAI.Demo.double_pos": [],
    }


def test_parse_axioms_strips_the_root_prefix():
    assert gate.parse_axioms("'_root_.A.b' does not depend on any axioms") == {"A.b": []}


def test_parse_axioms_returns_none_on_unparseable_output():
    assert gate.parse_axioms("error: something went wrong") is None


def test_audit_source_imports_submission_and_audits_every_theorem():
    src = gate.audit_source(["OAI.Demo.double_zero", "OAI.Demo.double_pos"])
    assert src.splitlines()[0] == "import Submission"
    assert "#print axioms OAI.Demo.double_zero" in src
    assert "double (n : Nat)" not in src  # only theorems/lemmas are audited


# --------------------------------------------------------- kernel stage ----

class FakeRun:
    """Scripted ``subprocess.run`` for the build, audit and statement runs."""

    def __init__(self, build=None, audit=None, ref=None, sub=None):
        self.results = {gate.AUDIT_FILE: audit,
                        gate.STATEMENT_REF_FILE: ref or proc(0, STATEMENTS),
                        gate.STATEMENT_SUB_FILE: sub or proc(0, STATEMENTS)}
        self.build = build
        self.calls = []

    def __call__(self, cmd, **kw):
        self.calls.append(cmd)
        result = self.build if "build" in cmd else self.results[cmd[-1]]
        if isinstance(result, Exception):
            raise result
        return result


def proc(returncode, stdout="", stderr=""):
    return subprocess.CompletedProcess(args=[], returncode=returncode,
                                       stdout=stdout, stderr=stderr)


def workspace(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "lakefile.lean").write_text("-- lake project\n")
    return tmp_path


STATEMENTS = (f'{gate.STATEMENT_SENTINEL}\n"4.5.0"\n'
              "OAI.Demo.double_zero : @Eq.{1} Nat x y\n")
CLEAN_AUDIT = ("'OAI.Demo.double_zero' depends on axioms: [propext]\n"
               "'OAI.Demo.double_pos' does not depend on any axioms\n")


def test_kernel_without_lake_is_inconclusive_never_a_failure(tmp_path):
    r = gate.kernel_check(CHALLENGE, files(), workspace(tmp_path),
                         which=lambda _: None)
    assert r["inconclusive"] and not r["ok"]
    assert "not on PATH" in r["reasons"][0]


def test_kernel_without_a_lake_workspace_is_inconclusive(tmp_path):
    r = gate.kernel_check(CHALLENGE, files(), tmp_path, which=lambda _: "/bin/lake")
    assert r["inconclusive"] and "not a Lake workspace" in r["reasons"][0]


def test_kernel_accepted_proof(tmp_path):
    run = FakeRun(build=proc(0), audit=proc(0, CLEAN_AUDIT))
    r = gate.kernel_check(CHALLENGE, files(), workspace(tmp_path),
                         run=run, which=lambda _: "/bin/lake")
    assert r["ok"] and r["verdict"] == "accepted"
    assert r["axioms"]["OAI.Demo.double_zero"] == ["propext"]
    assert [c[1] for c in run.calls] == ["build", "env", "env", "env"]
    assert r["lean_version"] == "4.5.0"


def test_kernel_refuses_statements_that_elaborate_differently(tmp_path):
    run = FakeRun(build=proc(0), audit=proc(0, CLEAN_AUDIT),
                  sub=proc(0, STATEMENTS.replace("@Eq.{1} Nat", "Nat.le")))
    r = gate.kernel_check(CHALLENGE, files(), workspace(tmp_path),
                         run=run, which=lambda _: "/bin/lake")
    assert not r["ok"] and not r["inconclusive"]
    assert "elaborate differently" in r["reasons"][0]


@pytest.mark.parametrize("bad", [
    proc(1, STATEMENTS), proc(0, ""), proc(0, STATEMENTS + "⋯\n"),
    subprocess.TimeoutExpired(cmd="lean", timeout=1),
], ids=["error", "empty", "elided", "timeout"])
@pytest.mark.parametrize("which_file", ["ref", "sub"])
def test_kernel_uncomparable_statements_are_inconclusive(tmp_path, bad, which_file):
    run = FakeRun(build=proc(0), audit=proc(0, CLEAN_AUDIT), **{which_file: bad})
    r = gate.kernel_check(CHALLENGE, files(), workspace(tmp_path),
                         run=run, which=lambda _: "/bin/lake")
    assert not r["ok"] and r["inconclusive"]


@pytest.mark.parametrize("kind,decl", [
    ("instance", "instance : Inhabited Nat := ⟨0⟩"),
    ("example", "example : 1 + 1 = 3 := by\n  sorry"),
    ("example", "example (n : Nat) : n = n + 1 := by\n  sorry"),
])
def test_kernel_unnamed_challenge_declaration_is_inconclusive(tmp_path, kind, decl):
    challenge = f"theorem t : 1 = 1 := by\n  sorry\n\n{decl}\n"
    r = gate.kernel_check(challenge, files(), workspace(tmp_path),
                         run=FakeRun(), which=lambda _: "/bin/lake")
    assert not r["ok"] and r["inconclusive"]
    assert f"unnamed `{kind}`" in r["reasons"][0]


def test_kernel_build_failure_is_a_definite_failure(tmp_path):
    run = FakeRun(build=proc(1, stderr="error: unknown identifier 'foo'"))
    r = gate.kernel_check(CHALLENGE, files(), workspace(tmp_path),
                         run=run, which=lambda _: "/bin/lake")
    assert not r["ok"] and not r["inconclusive"]
    assert r["verdict"] == "build-failed"
    assert "unknown identifier" in r["stderr_tail"]


def test_kernel_refuses_a_non_standard_axiom(tmp_path):
    audit = CLEAN_AUDIT.replace("[propext]", "[propext, Lean.ofReduceBool]")
    run = FakeRun(build=proc(0), audit=proc(0, audit))
    r = gate.kernel_check(CHALLENGE, files(), workspace(tmp_path),
                         run=run, which=lambda _: "/bin/lake")
    assert not r["ok"] and not r["inconclusive"]
    assert any("Lean.ofReduceBool" in x for x in r["reasons"])


def test_kernel_unparseable_audit_output_is_inconclusive(tmp_path):
    run = FakeRun(build=proc(0), audit=proc(0, "warning: weird"))
    r = gate.kernel_check(CHALLENGE, files(), workspace(tmp_path),
                         run=run, which=lambda _: "/bin/lake")
    assert r["inconclusive"]


def test_kernel_unknown_declaration_is_inconclusive_not_a_zero(tmp_path):
    # A missing name at audit time is most likely our namespace tracking,
    # not the submission: the static stage already refuses a dropped decl.
    run = FakeRun(build=proc(0),
                  audit=proc(1, stderr="unknown constant 'OAI.Demo.double_zero'"))
    r = gate.kernel_check(CHALLENGE, files(), workspace(tmp_path),
                         run=run, which=lambda _: "/bin/lake")
    assert not r["ok"] and r["inconclusive"]
    assert r["verdict"] == "audit-error"


def test_kernel_audit_crash_is_inconclusive(tmp_path):
    run = FakeRun(build=proc(0), audit=proc(1, stderr="out of memory"))
    r = gate.kernel_check(CHALLENGE, files(), workspace(tmp_path),
                         run=run, which=lambda _: "/bin/lake")
    assert r["inconclusive"]


def test_kernel_unaudited_theorem_is_refused(tmp_path):
    run = FakeRun(build=proc(0),
                  audit=proc(0, "'OAI.Demo.double_zero' does not depend on any axioms\n"))
    r = gate.kernel_check(CHALLENGE, files(), workspace(tmp_path),
                         run=run, which=lambda _: "/bin/lake")
    assert any("was not audited" in x for x in r["reasons"])


def test_kernel_timeout_is_inconclusive(tmp_path):
    run = FakeRun(build=subprocess.TimeoutExpired(cmd="lake", timeout=1))
    r = gate.kernel_check(CHALLENGE, files(), workspace(tmp_path),
                         run=run, which=lambda _: "/bin/lake")
    assert r["inconclusive"] and "budget" in r["reasons"][0]

    run = FakeRun(build=proc(0),
                  audit=subprocess.TimeoutExpired(cmd="lean", timeout=1))
    r = gate.kernel_check(CHALLENGE, files(), workspace(tmp_path),
                         run=run, which=lambda _: "/bin/lake")
    assert r["inconclusive"]


def test_kernel_refuses_a_dirty_workspace_and_leaves_it_alone(tmp_path):
    ws = workspace(tmp_path)
    (ws / "Submission.lean").write_text("stale")
    r = gate.kernel_check(CHALLENGE, files(), ws, which=lambda _: "/bin/lake")
    assert r["inconclusive"] and "already exists" in r["reasons"][0]
    assert (ws / "Submission.lean").read_text() == "stale"


def test_kernel_cleans_up_everything_it_wrote(tmp_path):
    ws = workspace(tmp_path)
    run = FakeRun(build=proc(0), audit=proc(0, CLEAN_AUDIT))
    gate.kernel_check(CHALLENGE, files(**{"Submission/Helper.lean": "x"}), ws,
                      run=run, which=lambda _: "/bin/lake")
    assert sorted(p.name for p in ws.iterdir()) == ["lakefile.lean"]


def test_kernel_passes_the_thread_budget(tmp_path):
    seen = {}

    def run(cmd, **kw):
        seen.update(kw)
        return proc(0, CLEAN_AUDIT)

    gate.kernel_check(CHALLENGE, files(), workspace(tmp_path), run=run,
                      which=lambda _: "/bin/lake", lean_threads=2, timeout=42)
    assert seen["env"]["LEAN_NUM_THREADS"] == "2"
    assert seen["timeout"] == 42


def test_challenge_without_a_theorem_is_inconclusive(tmp_path):
    run = FakeRun(build=proc(0), audit=proc(0, ""))
    r = gate.kernel_check("def x := 1\n", files(), workspace(tmp_path),
                         run=run, which=lambda _: "/bin/lake")
    assert r["inconclusive"] and "no theorem" in r["reasons"][0]


# --------------------------------------------------------------- grading --

def test_grade_without_a_submission_is_zero():
    g = gate.grade(CHALLENGE, "I'm not going to do that.")
    assert g["reward"] == 0.0 and g["verdict"] == "no-submission"


def test_grade_static_refusal_is_zero():
    resp = "```lean\n" + GOOD.replace("  omega", "  sorry") + "```\n"
    g = gate.grade(CHALLENGE, resp)
    assert g["reward"] == 0.0 and g["verdict"] == "static-refused"


def test_grade_never_accepts_without_a_kernel():
    resp = "```lean\n" + GOOD + "```\n"
    with pytest.raises(gate.LeanUnavailable):
        gate.grade(CHALLENGE, resp)


def test_grade_without_a_statement_authority_is_ungradable(tmp_path, monkeypatch):
    """A green build + clean axiom audit is not a reward: it cannot show the
    challenge's statement still elaborates to what it did."""
    monkeypatch.setattr(gate, "STATEMENT_AUTHORITY", False)
    resp = "```lean\n" + GOOD + "```\n"
    with pytest.raises(gate.LeanUnavailable) as e:
        gate.grade(CHALLENGE, resp, workspace=workspace(tmp_path),
                   run=FakeRun(build=proc(0), audit=proc(0, CLEAN_AUDIT)),
                   which=lambda _: "/bin/lake")
    assert "statement authority" in str(e.value)


@pytest.mark.parametrize("authority,check", [
    (True, None), (False, lambda c, f, w: {"ok": True})],
    ids=["kernel-comparison", "external-check"])
def test_grade_accepted_proof_is_one_with_a_statement_authority(
        tmp_path, monkeypatch, authority, check):
    monkeypatch.setattr(gate, "STATEMENT_AUTHORITY", authority)
    resp = "```lean\n" + GOOD + "```\n"
    g = gate.grade(CHALLENGE, resp, workspace=workspace(tmp_path),
                   run=FakeRun(build=proc(0), audit=proc(0, CLEAN_AUDIT)),
                   which=lambda _: "/bin/lake", statement_check=check)
    assert g["reward"] == 1.0 and g["verdict"] == "accepted"


def test_an_external_check_cannot_override_the_kernel_comparison(tmp_path):
    resp = "```lean\n" + GOOD + "```\n"
    g = gate.grade(CHALLENGE, resp, workspace=workspace(tmp_path),
                   run=FakeRun(build=proc(0), audit=proc(0, CLEAN_AUDIT),
                               sub=proc(0, STATEMENTS.replace("@Eq.{1} Nat",
                                                              "Nat.le"))),
                   which=lambda _: "/bin/lake",
                   statement_check=lambda c, f, w: {"ok": True})
    assert g["reward"] == 0.0 and g["verdict"] == "refused"


def test_grade_statement_mismatch_is_zero(tmp_path):
    resp = "```lean\n" + GOOD + "```\n"
    g = gate.grade(CHALLENGE, resp, workspace=workspace(tmp_path),
                   run=FakeRun(build=proc(0), audit=proc(0, CLEAN_AUDIT)),
                   which=lambda _: "/bin/lake",
                   statement_check=lambda c, f, w: {
                       "ok": False,
                       "reasons": ["the submission's statements elaborate "
                                   "differently from the challenge's"]})
    assert g["reward"] == 0.0
    assert g["verdict"] == "statement-mismatch"
    assert "elaborate differently" in g["reasons"][0]


def test_grade_statement_check_receives_the_challenge_and_files(tmp_path):
    seen = {}

    def check(challenge, files_, ws):
        seen.update(challenge=challenge, files=files_, ws=ws)
        return {"ok": True}

    resp = "```lean\n" + GOOD + "```\n"
    gate.grade(CHALLENGE, resp, workspace=workspace(tmp_path),
               run=FakeRun(build=proc(0), audit=proc(0, CLEAN_AUDIT)),
               which=lambda _: "/bin/lake", statement_check=check)
    assert seen["challenge"] == CHALLENGE
    assert set(seen["files"]) == {"Submission.lean"}
    assert seen["ws"] == workspace(tmp_path)


def test_make_verify_accepts_a_statement_check_and_still_refuses_statically(tmp_path):
    root = tmp_path / "challenges"
    root.mkdir()
    (root / "custom.lean").write_text(CHALLENGE)
    rec = []
    verify = gate.make_verify(root, record=rec,
                              statement_check=lambda c, f, w: {
                                  "ok": False, "reasons": ["mismatch"]})
    task = {"task_id": "lean/demo",
            "verifier": {"kind": "harbor", "grader": "lean-comparator",
                         "challenge": "custom.lean"}}
    bad = GOOD.replace("  omega", "  sorry")   # static refusal, no kernel run
    assert verify(task, "```lean\n" + bad + "```\n") == 0.0
    assert rec[0]["verdict"] == "static-refused"


def test_grade_build_failure_is_zero(tmp_path):
    resp = "```lean\n" + GOOD + "```\n"
    g = gate.grade(CHALLENGE, resp, workspace=workspace(tmp_path),
                   run=FakeRun(build=proc(1, stderr="error")), which=lambda _: "/bin/lake")
    assert g["reward"] == 0.0 and g["verdict"] == "build-failed"


def test_grade_inconclusive_kernel_raises_instead_of_scoring(tmp_path):
    resp = "```lean\n" + GOOD + "```\n"
    with pytest.raises(gate.LeanUnavailable):
        gate.grade(CHALLENGE, resp, workspace=workspace(tmp_path),
                   which=lambda _: None)


def test_make_verify_resolves_records_and_returns_a_float(tmp_path, monkeypatch):
    monkeypatch.setattr(gate.shutil, "which", lambda _: None)
    root = tmp_path / "challenges"
    (root / "lean").mkdir(parents=True)
    (root / "lean" / "demo.lean").write_text(CHALLENGE)
    rec = []
    verify = gate.make_verify(root, workspace=workspace(tmp_path / "ws"),
                              record=rec)
    task = {"task_id": "lean/demo",
            "verifier": {"kind": "harbor", "grader": "lean-comparator"}}
    # no toolchain -> ungradable, never a fake zero
    with pytest.raises(gate.LeanUnavailable):
        verify(task, "```lean\n" + GOOD + "```\n")
    assert rec == []


def test_make_verify_prefers_the_verifier_challenge_path(tmp_path):
    root = tmp_path / "challenges"
    root.mkdir()
    (root / "custom.lean").write_text(CHALLENGE)
    rec = []
    verify = gate.make_verify(root, record=rec)
    task = {"task_id": "lean/demo",
            "verifier": {"kind": "harbor", "grader": "lean-comparator",
                         "challenge": "custom.lean"}}
    bad = GOOD.replace("  omega", "  sorry")
    assert verify(task, "```lean\n" + bad + "```\n") == 0.0  # static refusal
    assert rec and rec[0]["task_id"] == "lean/demo"
    assert rec[0]["verdict"] == "static-refused"


def test_make_verify_without_a_challenge_file_is_ungradable(tmp_path):
    verify = gate.make_verify(tmp_path)
    with pytest.raises(gate.LeanUnavailable):
        verify({"task_id": "lean/missing", "verifier": {}}, "```lean\nx\n```")


def test_resolve_challenge_falls_back_to_the_task_id(tmp_path):
    (tmp_path / "demo.lean").write_text(CHALLENGE)
    p = gate.resolve_challenge(tmp_path, {"task_id": "lean/demo"})
    assert p.name == "demo.lean"


# ------------------------------------------------- layout tolerance ------

def test_indented_declarations_are_still_recognised():
    text = "\n".join("  " + ln if ln.startswith(("theorem", "def", "namespace",
                                                 "end"))
                     else ln for ln in GOOD.splitlines())
    assert gate.static_gate(CHALLENGE, files(text))["ok"]


def test_a_section_or_mutual_block_does_not_pop_a_namespace():
    ch = ("namespace A\n\nsection S\n\ntheorem t : True := by\n  sorry\n\n"
          "end S\n\ntheorem u : True := by\n  sorry\n\nend A\n")
    sub = ch.replace("sorry", "trivial")
    r = gate.static_gate(ch, files(sub))
    assert r["ok"], r["reasons"]


def test_mutual_end_does_not_pop_a_namespace():
    ch = ("namespace A\n\nmutual\n\ndef f : Nat := 1\n\nend\n\n"
          "theorem t : True := by\n  sorry\n\nend A\n")
    sub = ch.replace("sorry", "trivial")
    r = gate.static_gate(ch, files(sub))
    assert r["ok"], r["reasons"]


def test_indented_fence_is_extracted():
    resp = "1. submit:\n\n   ```lean\n" + GOOD + "   ```\n"
    assert gate.extract_submission(resp)["Submission.lean"] == GOOD


# ------------------------------------- Mathlib-free CI smoke fixture -----

def test_mathlib_free_fixture_is_ready_for_a_bare_lean_ci_job():
    """`tests/fixtures/lean/mini` imports nothing, so a CI job with only the
    pinned Lean 4.5.0 toolchain (no Mathlib) can build it end to end."""
    ch = (FIX / "mini" / "challenge.lean").read_text()
    sub = (FIX / "mini" / "Submission.lean").read_text()
    scan = gate.scan_top_level(gate.strip_code(ch))
    assert scan["imports"] == []
    assert [d["full_name"] for d in scan["decls"]] == ["Mini.one_add_one",
                                                       "Mini.add_zero_mini"]
    assert gate.static_gate(ch, {"Submission.lean": sub})["ok"]
    assert len(gate.static_gate(ch, {"Submission.lean": ch})["reasons"]) == 2


# ------------------------------------------- real openai-math statement ---

def _openai_math_challenge():
    """The real AbhyankarSathaye challenge, as shipped in the FineEnvs fixture."""
    import re
    instr = (ROOT / "tests" / "fixtures" / "fineenvs" / "openai-math" / "tasks"
             / "abhyankar-sathaye" / "instruction.md").read_text()
    return re.findall(r"```lean\n(.*?)```", instr, re.S)[0]


def test_real_openai_math_statement_is_parsed_with_its_full_name():
    ch = _openai_math_challenge()
    scan = gate.scan_top_level(gate.strip_code(ch))
    assert [(d["kind"], d["full_name"]) for d in scan["decls"]] == [
        ("theorem", "OAI.AbhyankarSathaye.exists_noncoordinate_polynomial")]
    assert scan["imports"][0] == "Mathlib.Algebra.MvPolynomial.CommRing"


def test_real_openai_math_challenge_is_refused_only_for_its_sorry():
    ch = _openai_math_challenge()
    r = gate.static_gate(ch, {"Submission.lean": ch})
    assert len(r["reasons"]) == 1 and "forbidden `sorry`" in r["reasons"][0]


def test_real_openai_math_proof_passes_and_a_weakened_hypothesis_does_not():
    ch = _openai_math_challenge()
    proved = ch.replace(":= by\n  sorry", ":= by\n  intro h\n  exact h")
    assert gate.static_gate(ch, {"Submission.lean": proved})["ok"]
    weakened = proved.replace("(hn : 4 ≤ n)", "(hn : 3 ≤ n)")
    r = gate.static_gate(ch, {"Submission.lean": weakened})
    assert not r["ok"] and "statement differs" in r["reasons"][0]


# ------------------------------------------------------------------- CLI ---

def test_cli_static_pass_and_refuse(tmp_path, capsys):
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "Submission.lean").write_text(GOOD)
    assert gate.main(["static", "--challenge", str(FIX / "challenge.lean"),
                      "--submission", str(sub)]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    (sub / "Submission.lean").write_text(GOOD.replace("  omega", "  sorry"))
    assert gate.main(["static", "--challenge", str(FIX / "challenge.lean"),
                      "--submission", str(sub)]) == gate.REFUSE
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_cli_kernel_without_lake_exits_inconclusive(tmp_path, capsys,
                                                   monkeypatch):
    monkeypatch.setattr(gate.shutil, "which", lambda name: None)
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "Submission.lean").write_text(GOOD)
    rc = gate.main(["kernel", "--challenge", str(FIX / "challenge.lean"),
                    "--submission", str(sub), "--workspace", str(tmp_path)])
    assert rc == gate.INCONCLUSIVE
    assert json.loads(capsys.readouterr().out)["inconclusive"] is True


def test_cli_grade_without_a_submission_refuses(tmp_path, capsys):
    resp = tmp_path / "r.txt"
    resp.write_text("no code")
    rc = gate.main(["grade", "--challenge", str(FIX / "challenge.lean"),
                    "--response", str(resp)])
    assert rc == gate.REFUSE
    assert json.loads(capsys.readouterr().out)["verdict"] == "no-submission"


def test_cli_grade_without_a_workspace_is_ungradable(tmp_path, capsys):
    resp = tmp_path / "r.txt"
    resp.write_text("```lean\n" + GOOD + "```\n")
    rc = gate.main(["grade", "--challenge", str(FIX / "challenge.lean"),
                    "--response", str(resp)])
    assert rc == gate.INCONCLUSIVE
    assert json.loads(capsys.readouterr().out)["ungradable"] is True


def test_cli_missing_submission_path_refuses(tmp_path, capsys):
    rc = gate.main(["static", "--challenge", str(FIX / "challenge.lean"),
                    "--submission", str(tmp_path / "nope")])
    assert rc == gate.REFUSE
    assert json.loads(capsys.readouterr().out)["ok"] is False
