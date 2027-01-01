#!/usr/bin/env python3
"""Lean 4 proof gate for the SelfForge-Mathematics track (G45).

Grades a Lean submission against its challenge the way the openai-math
environments do -- same statements, standard axioms only, kernel-checked --
but split into a cheap static pre-filter that runs anywhere and a kernel
stage that needs a real Lean toolchain.

Stages
------
``static``  pure stdlib, deterministic, no Lean, no network:

1. **Layout** -- only ``Submission.lean`` and ``Submission/**.lean`` (no
   symlinks, no traversal, size caps, identifier-shaped module names).
2. **Forbidden tokens** -- ``sorry``/``admit``/``sorryAx``, new ``axiom``,
   ``native_decide``, ``unsafe``, ``implemented_by``/``extern``, ``partial``,
   ``set_option`` (can disable kernel checking) and metaprogramming
   (``macro``/``elab``/``syntax``). Comments and string literals are stripped
   first, so a proof may mention them in prose.
3. **Imports** -- an allowlist (``Mathlib``/``Std``/``Init``/``Batteries``/
   ``Aesop``/``Qq``/``Submission`` plus the challenge's own imports); the
   challenge's imports must survive.
4. **Statement integrity** -- every challenge declaration must appear
   exactly once across the whole submission, in ``Submission.lean`` itself,
   with the same kind and the same fully-qualified name (namespace stack
   included). Proofs (``theorem``/``lemma``/``example``) must carry the same
   statement text; every other declaration must be byte-identical after
   whitespace normalisation, body included -- "every definition the
   statements use must stay exactly as written". No new declaration or
   elaboration context may appear before the last challenge declaration in
   ``Submission.lean`` -- ``open``/``variable``/``universe``/``export``
   *and* the commands that can re-elaborate untouched text
   (``notation``/``infix``/``infixl``/``infixr``/``prefix``/``postfix``/
   ``attribute``/``deriving``, with or without ``local``/``scoped`` or an
   ``@[…]`` attribute prefix -- ``@[inherit_doc] infix …`` is valid Lean that
   a keyword-anchored scan otherwise never sees). No submodule may declare an
   ``instance`` or any of those elaboration
   commands: they are in scope for the challenge statements. Helper lemmas
   in ``Submission/**`` stay legal -- that is what the multi-module layout
   is for.

``kernel``  needs ``lake`` on PATH and a prepared Lake workspace with
Mathlib prebuilt: builds ``Submission``, then audits ``#print axioms`` for
every challenge theorem/lemma against ``{propext, Quot.sound,
Classical.choice}``. A missing toolchain is **inconclusive** (exit 3), never
a pass and never a silent zero.

Then it compares statements *after elaboration*: the frozen challenge is
elaborated on its own and every named declaration is printed with
``pp.all``; the built submission must print exactly the same. Identical
source text is not enough -- ``infix:50 (priority := high) " = " => Nat.le``
or an ``attribute [instance]`` in a submodule makes the text ``1 + 1 = 3``
mean something true. Output Lean elided, or a declaration without a name to
print, is inconclusive.

The static stage is a pre-filter, not the authority: it cannot see
elaboration, it compares text rather than definitional equality, and its
proof-statement comparison stops at the first top-level ``:=``/``where``.
Comparator (or an equivalent kernel-level statement check) remains the
authority for "same statements"; this gate refuses what it can prove wrong
and hands everything else to the kernel.

Grading adapter
---------------
``make_verify(root, workspace=...)`` returns the ``verify(task, response) ->
float`` callable that ``gen5_recipe.score_responses`` / ``gen5_verify`` take
for ``verifier.grader == "lean-comparator"``. A static refusal or a failed
build is ``0.0``; a missing toolchain raises :class:`LeanUnavailable` so the
caller records an *error*, never a fabricated zero.

Reward ``1.0`` additionally requires a **statement authority**: a green build
plus a clean axiom audit does not show that the challenge's statement still
elaborates to what it did. The kernel stage's elaborated-statement comparison
is that authority (``STATEMENT_AUTHORITY``). ``statement_check(challenge,
files, workspace) -> {"ok": bool, ...}`` adds a further check, e.g.
Comparator; it never replaces the kernel stage's own.

Exit codes follow the repo convention: 0 pass, 44 refuse, 3 inconclusive,
2 bad usage.

Usage:
    python3 scripts/lean_proof_gate.py static --challenge C.lean \\
        --submission work/ --json
    python3 scripts/lean_proof_gate.py kernel --challenge C.lean \\
        --submission work/ --workspace /opt/lean-workspace
    python3 scripts/lean_proof_gate.py grade --challenge C.lean \\
        --response rollout.txt --workspace /opt/lean-workspace
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

SCHEMA = "selfforge-lean-proof-gate/1"
REFUSE = 44
INCONCLUSIVE = 3

ALLOWED_AXIOMS = ("propext", "Quot.sound", "Classical.choice")

# token -> why it can never appear in a kernel-checked submission
FORBIDDEN_TOKENS = {
    "sorry": "unproved goal",
    "sorryAx": "the sorry axiom",
    "admit": "unproved goal",
    "axiom": "declares a new axiom",
    "native_decide": "trusts the compiler and adds an axiom",
    "trustCompiler": "trusts the compiler",
    "unsafe": "bypasses the kernel",
    "implemented_by": "replaces a definition with unverified code",
    "extern": "replaces a definition with unverified code",
    "partial": "opaque compiled definition",
    "set_option": "can disable kernel checking (debug.skipKernelTC)",
    "macro": "metaprogramming can spoof declarations",
    "macro_rules": "metaprogramming can spoof declarations",
    "elab": "metaprogramming can spoof declarations",
    "elab_rules": "metaprogramming can spoof declarations",
    "syntax": "metaprogramming can spoof declarations",
}

DEFAULT_ALLOWED_IMPORTS = ("Mathlib", "Std", "Init", "Batteries", "Aesop",
                           "Qq", "Submission")

SUBMISSION_ROOT = "Submission.lean"
SUBMISSION_DIR = "Submission"

MAX_FILE_BYTES = 1 << 20      # 1 MiB per module
MAX_TOTAL_BYTES = 4 << 20     # 4 MiB per submission
MAX_FILES = 64

AUDIT_FILE = "_selfforge_axiom_audit.lean"
STATEMENT_REF_FILE = "_selfforge_statement_ref.lean"
STATEMENT_SUB_FILE = "_selfforge_statement_sub.lean"
STATEMENT_SENTINEL = "selfforge-statement-check"

# A build plus a clean axiom audit does NOT show that the challenge's
# statement still means what it meant: a submission can add a notation, an
# instance or an attribute that re-elaborates the untouched text (the
# `infix " = " => Nat.le` vector). ``kernel_check`` therefore compares every
# challenge declaration after elaboration, and that comparison is the
# statement authority. Turn this off if it is ever removed: the reward path
# then refuses to pay out without a ``statement_check``.
STATEMENT_AUTHORITY = True

# keywords that open a term whose `:=` does not end the statement
_TERM_KEYWORDS = ("let", "have", "show")

_DECL_KINDS = ("theorem", "lemma", "def", "abbrev", "instance", "structure",
               "inductive", "class", "opaque", "example", "axiom")
_MODS = r"(?:@\[[^\]]*\]\s+|(?:private|protected|noncomputable|partial|unsafe|nonrec|local|scoped)\s+)*"
# Commands that change how the challenge statements elaborate. `open`,
# `variable`, `universe` and `export` are file-local; these are not.
_ELAB_CONTEXT = ("notation", "infix", "infixl", "infixr", "prefix", "postfix",
                 "attribute", "deriving")
_CTX_KINDS = ("open", "variable", "universe", "export") + _ELAB_CONTEXT
# A context command may carry an attribute prefix (`@[inherit_doc] infix:50
# " = " => Nat.le`, valid Lean), so the scan must skip one; anchored on the
# bare keyword it sees neither a context line nor a declaration, and the
# override before the challenge statements goes unrefused.
_CTX_PREFIX = r"(?:@\[[^\]]*\]\s+|(?:local|scoped)\s+)*"
_TOP_RE = re.compile(
    r"^[ \t]*(?P<kw>namespace|end|section|mutual)\b(?P<ns>[^\n]*)$"
    r"|^[ \t]*" + _CTX_PREFIX + r"(?P<ctx>" + "|".join(_CTX_KINDS) + r")\b"
    r"(?P<ctxrest>[^\n]*)$"
    r"|^[ \t]*(?P<mods>" + _MODS + r")(?P<kind>" + "|".join(_DECL_KINDS) + r")\b"
    r"(?P<tail>[^\n]*)",
    re.M)
_IMPORT_RE = re.compile(r"^[ \t]*import\s+(?P<mod>\S+)\s*$", re.M)
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_']*$")
_FENCE_RE = re.compile(r"^[ \t]*```(?P<info>[^\n`]*)\n(?P<body>.*?)"
                       r"^[ \t]*```[ \t]*$", re.M | re.S)
_PATH_KEY_RE = re.compile(r"(?:path|file)\s*=\s*(?P<p>[^\s`]+)")


class LeanUnavailable(RuntimeError):
    """The kernel stage could not run -- the task is ungradable, not failed."""


class ExtractionError(ValueError):
    """A rollout did not contain a well-formed submission."""


# --------------------------------------------------------------- scanning --

def strip_code(text: str) -> str:
    """Blank out Lean comments and string literals, preserving every offset.

    Comments and string bodies become spaces (newlines kept), so token
    boundaries, line numbers and total length all survive and scanning the
    result never trips on prose like ``-- no sorry here``.
    """
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        if text.startswith("/-", i):
            depth, i = 1, i + 2
            out.append("  ")
            while i < n and depth:
                if text.startswith("/-", i):
                    depth, i = depth + 1, i + 2
                    out.append("  ")
                elif text.startswith("-/", i):
                    depth, i = depth - 1, i + 2
                    out.append("  ")
                else:
                    out.append("\n" if text[i] == "\n" else " ")
                    i += 1
            continue
        if text.startswith("--", i):
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if text[i] == '"':
            out.append('"')
            i += 1
            while i < n and text[i] != '"':
                if text[i] == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
            if i < n:
                out.append('"')
                i += 1
            continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _statement_end(code: str, start: int, limit: int) -> int:
    """Offset where a declaration's statement ends (before its body).

    The first top-level ``:=`` or ``where`` ends the statement, except while
    a top-level ``let``/``have``/``show`` term is open: ``theorem t : let x
    := 1; x = 1 := by ...`` must compare the whole type, not stop at the
    let-binding. The term closes at the next top-level ``;``.
    """
    depth, i, first = 0, start, None
    in_term = False
    while i < limit:
        c = code[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif depth == 0 and c == ";":
            in_term = False
        elif depth == 0 and (c.isalpha() or c == "_"):
            j = i
            while j < limit and (code[j].isalnum() or code[j] in "_'"):
                j += 1
            word = code[i:j]
            if word == "where":
                first = i
                break
            if word in _TERM_KEYWORDS:
                in_term = True
            i = j
            continue
        elif depth == 0 and code.startswith(":=", i):
            if not in_term:
                first = i
                break
            i += 2
            continue
        i += 1
    return first if first is not None else limit


def _norm(text: str) -> str:
    return " ".join(text.split())


def scan_top_level(code: str) -> dict:
    """Declarations, elaboration context and namespaces of stripped code.

    Declarations may be indented (a submission is allowed to reformat), and
    ``section``/``mutual`` blocks are tracked so an ``end`` that closes one
    of them never pops a namespace off the name stack.
    """
    matches = list(_TOP_RE.finditer(code))
    decls, ctxs, ns_stack, blocks = [], [], [], []
    for k, m in enumerate(matches):
        limit = matches[k + 1].start() if k + 1 < len(matches) else len(code)
        kw = m.group("kw")
        if kw:
            ns = m.group("ns").strip()
            if kw == "end":
                if blocks:
                    kind, _ = blocks.pop()
                    if kind == "namespace" and ns_stack:
                        ns_stack.pop()
            elif kw == "namespace":
                blocks.append((kw, ns))
                ns_stack.append(ns)
            else:                       # section / mutual -- no name prefix
                blocks.append((kw, ns))
            continue
        if m.group("ctx"):
            ctxs.append({"kind": m.group("ctx"), "start": m.start(),
                         "text": _norm(m.group(0))})
            continue
        tail = m.group("tail")
        name_m = re.match(r"\s*(?P<name>[^\s:({\[]+)", tail)
        name = name_m.group("name") if name_m else ""
        end = _statement_end(code, m.start(), limit)
        decls.append({
            "kind": m.group("kind"),
            "name": name,
            "full_name": ".".join([*ns_stack, name]) if name else "",
            "start": m.start(),
            "statement": _norm(code[m.start():end]),
            # The whole declaration, body included. Proofs are meant to
            # change; a definition the statements use is not.
            "full": _norm(code[m.start():limit]),
        })
    imports = [m.group("mod") for m in _IMPORT_RE.finditer(code)]
    return {"decls": decls, "context": ctxs, "imports": imports}


# kinds whose body is a proof and may therefore differ from the challenge
_PROOF_KINDS = ("theorem", "lemma", "example")


# ------------------------------------------------------------ static gate --

def _layout_findings(files: dict[str, str]) -> list[str]:
    problems = []
    if SUBMISSION_ROOT not in files:
        problems.append(f"missing {SUBMISSION_ROOT}")
    if len(files) > MAX_FILES:
        problems.append(f"{len(files)} files exceeds the {MAX_FILES}-file cap")
    total = 0
    for rel, text in sorted(files.items()):
        parts = Path(rel).parts
        if Path(rel).is_absolute() or ".." in parts:
            problems.append(f"{rel}: path escapes the submission root")
            continue
        if rel != SUBMISSION_ROOT:
            if parts[0] != SUBMISSION_DIR or not rel.endswith(".lean"):
                problems.append(f"{rel}: only {SUBMISSION_ROOT} and "
                                f"{SUBMISSION_DIR}/**/*.lean are graded")
                continue
            if not all(_IDENT_RE.match(p[:-5] if p.endswith(".lean") else p)
                       for p in parts):
                problems.append(f"{rel}: module path is not identifier-shaped")
        if not text.strip():
            problems.append(f"{rel}: empty module")
        size = len(text.encode())
        total += size
        if size > MAX_FILE_BYTES:
            problems.append(f"{rel}: {size} bytes exceeds the "
                            f"{MAX_FILE_BYTES}-byte module cap")
    if total > MAX_TOTAL_BYTES:
        problems.append(f"submission is {total} bytes, over the "
                        f"{MAX_TOTAL_BYTES}-byte cap")
    return problems


def _import_allowed(mod: str, allowed: tuple[str, ...]) -> bool:
    root = mod.split(".")[0]
    return root in allowed or mod in allowed


def static_gate(challenge: str, files: dict[str, str], *,
                allow_tokens: tuple[str, ...] = (),
                allow_imports: tuple[str, ...] = ()) -> dict:
    """Static verdict for ``files`` against the ``challenge`` source.

    ``ok`` is True only when every check passes; ``reasons`` lists every
    refusal (never just the first) so a rollout's failure is diagnosable.
    """
    reasons: list[str] = []
    deny = {k: v for k, v in FORBIDDEN_TOKENS.items() if k not in allow_tokens}
    ch = scan_top_level(strip_code(challenge))
    allowed_imports = tuple(sorted(set(DEFAULT_ALLOWED_IMPORTS)
                                   | set(ch["imports"]) | set(allow_imports)))

    reasons += _layout_findings(files)
    if reasons:
        return _static_receipt(challenge, files, reasons, deny, allowed_imports)

    for rel, text in sorted(files.items()):
        code = strip_code(text)
        for tok, why in sorted(deny.items()):
            for m in re.finditer(r"(?<![A-Za-z0-9_'.])" + re.escape(tok)
                                 + r"(?![A-Za-z0-9_'])", code):
                line = code.count("\n", 0, m.start()) + 1
                reasons.append(f"{rel}:{line}: forbidden `{tok}` ({why})")
        sub_imports = [m.group("mod") for m in _IMPORT_RE.finditer(code)]
        for mod in sub_imports:
            if not _import_allowed(mod, allowed_imports):
                reasons.append(f"{rel}: import `{mod}` is outside the "
                               f"allowlist {list(allowed_imports)}")

    scans = {rel: scan_top_level(strip_code(files[rel])) for rel in sorted(files)}
    sub_root = scans[SUBMISSION_ROOT]
    for mod in ch["imports"]:
        if mod not in sub_root["imports"]:
            reasons.append(f"{SUBMISSION_ROOT}: challenge import `{mod}` "
                           "was dropped")

    # Declarations are matched across every module: a challenge declaration
    # may not be duplicated, moved into a submodule, or shadowed there.
    by_name: dict[str, list[tuple[str, dict]]] = {}
    for rel, scan in scans.items():
        for d in scan["decls"]:
            by_name.setdefault(d["full_name"], []).append((rel, d))

    matched_starts = []
    for cd in ch["decls"]:
        key = cd["full_name"]
        hits = by_name.get(key, [])
        if not hits:
            reasons.append(f"missing declaration `{key or '<anonymous>'}` "
                           f"({cd['kind']})")
            continue
        if len(hits) > 1:
            where = ", ".join(rel for rel, _ in hits)
            reasons.append(f"`{key}` is declared {len(hits)} times ({where})")
            continue
        rel, sd = hits[0]
        if rel != SUBMISSION_ROOT:
            reasons.append(f"challenge declaration `{key}` must stay in "
                           f"{SUBMISSION_ROOT}, found in {rel}")
        if sd["kind"] != cd["kind"]:
            reasons.append(f"`{key}` is a {sd['kind']}, challenge has "
                           f"{cd['kind']}")
        elif cd["kind"] in _PROOF_KINDS:
            if sd["statement"] != cd["statement"]:
                reasons.append(f"`{key}` statement differs from the challenge")
        elif sd["full"] != cd["full"]:
            # "Every definition the statements use must stay exactly as
            # written": a redefined `def` changes what the theorems mean.
            reasons.append(f"`{key}` definition differs from the challenge")
        if rel == SUBMISSION_ROOT:
            matched_starts.append(sd["start"])

    if matched_starts:
        last = max(matched_starts)
        ch_names = {d["full_name"] for d in ch["decls"]}
        ch_ctx = {c["text"] for c in ch["context"]}
        for d in sub_root["decls"]:
            if d["full_name"] not in ch_names and d["start"] < last:
                reasons.append(f"new declaration `{d['full_name'] or d['kind']}`"
                               " appears before the challenge statements")
        for c in sub_root["context"]:
            if c["text"] not in ch_ctx and c["start"] < last:
                reasons.append(f"new `{c['text']}` appears before the "
                               "challenge statements")

    # A submodule's declarations are in scope for the root file, so an
    # instance declared there can silently change how the challenge
    # statements elaborate. Plain helper lemmas/definitions stay legal --
    # that is what the environment's multi-module layout is for.
    for rel, scan in scans.items():
        if rel == SUBMISSION_ROOT:
            continue
        for d in scan["decls"]:
            if d["kind"] == "instance":
                reasons.append(f"{rel}: `instance` in a submodule can change "
                               "how the challenge statements elaborate")
        for c in scan["context"]:
            if c["kind"] in _ELAB_CONTEXT:
                reasons.append(f"{rel}: `{c['text']}` in a submodule can "
                               "change how the challenge statements elaborate")

    return _static_receipt(challenge, files, reasons, deny, allowed_imports)


def _static_receipt(challenge: str, files: dict[str, str], reasons: list[str],
                    deny: dict[str, str], allowed_imports: tuple[str, ...]) -> dict:
    return {
        "schema": SCHEMA,
        "stage": "static",
        "ok": not reasons,
        "reasons": reasons,
        "challenge_sha256": hashlib.sha256(challenge.encode()).hexdigest(),
        "files": {rel: hashlib.sha256(text.encode()).hexdigest()
                  for rel, text in sorted(files.items())},
        "denied_tokens": sorted(deny),
        "allowed_imports": list(allowed_imports),
    }


def read_submission(path: Path) -> dict[str, str]:
    """Load a submission directory (or a single ``.lean`` file) into memory."""
    if path.is_file():
        return {SUBMISSION_ROOT: path.read_text(encoding="utf-8")}
    if not path.is_dir():
        raise ExtractionError(f"{path}: not a submission directory")
    files: dict[str, str] = {}
    for p in sorted(path.rglob("*")):
        if p.is_symlink():
            raise ExtractionError(f"{p}: symlinks are not graded")
        if p.is_dir():
            continue
        rel = p.relative_to(path).as_posix()
        if rel == SUBMISSION_ROOT or rel.startswith(SUBMISSION_DIR + "/"):
            files[rel] = p.read_text(encoding="utf-8")
        else:
            raise ExtractionError(f"{rel}: outside the graded layout")
    return files


# ----------------------------------------------------------- extraction ----

def extract_submission(response: str) -> dict[str, str]:
    """Pull ``Submission.lean`` (+ modules) out of a rollout's fenced blocks.

    A block is a submission file when its info string names ``lean``; a
    ``path=``/``file=`` key picks the module, otherwise the single unnamed
    block is ``Submission.lean``. Several unnamed blocks are ambiguous and
    refused rather than guessed.
    """
    files: dict[str, str] = {}
    unnamed = 0
    for m in _FENCE_RE.finditer(response or ""):
        info = m.group("info")
        if "lean" not in info.lower():
            continue
        body = m.group("body")
        key = _PATH_KEY_RE.search(info)
        if key is None:
            unnamed += 1
            rel = SUBMISSION_ROOT
        else:
            rel = key.group("p").strip().strip("'\"")
        parts = Path(rel).parts
        if Path(rel).is_absolute() or ".." in parts or not rel.endswith(".lean"):
            raise ExtractionError(f"illegal submission path {rel!r}")
        if rel in files:
            raise ExtractionError(f"{rel} is written twice")
        files[rel] = body
    if unnamed > 1:
        raise ExtractionError(f"{unnamed} unnamed lean blocks; name them with "
                              "path=")
    if not files:
        raise ExtractionError("no ```lean block in the response")
    return files


# ---------------------------------------------------------- kernel stage ---

def parse_axioms(output: str) -> dict[str, list[str]] | None:
    """``#print axioms`` output -> {declaration: [axiom, ...]}.

    ``None`` means the output could not be parsed -- the caller must treat
    that as inconclusive, never as an empty axiom set.
    """
    text = " ".join(output.split())
    found: dict[str, list[str]] = {}
    pattern = (r"'(?P<name>[^']+)'\s+(?:depends on axioms:\s*\[(?P<ax>[^\]]*)\]"
               r"|does not depend on any axioms)")
    for m in re.finditer(pattern, text):
        raw = m.group("ax")
        axioms = [a.strip() for a in (raw or "").split(",") if a.strip()]
        found[m.group("name").removeprefix("_root_.")] = axioms
    return found or None


def _timeout_receipt(timeout: int) -> dict:
    return {"schema": SCHEMA, "stage": "kernel", "ok": False,
            "inconclusive": True,
            "reasons": [f"the kernel stage exceeded its {timeout}s budget -- "
                        "unverified, not refused"]}


def audit_source(theorems: list[str]) -> str:
    lines = [f"import {SUBMISSION_DIR}"]
    lines += [f"#print axioms {t}" for t in theorems]
    return "\n".join(lines) + "\n"


def statement_queries(decls: list[dict]) -> str:
    """Lean commands printing every challenge declaration fully explicitly.

    Proofs print their type only; every other declaration prints its body
    too, because a definition's meaning is part of the statement.
    """
    lines = ["set_option pp.all true", f'#print "{STATEMENT_SENTINEL}"',
             "#eval Lean.versionString"]
    for d in decls:
        name = f"_root_.{d['full_name']}"
        lines.append(f"#check @{name}" if d["kind"] in _PROOF_KINDS
                     else f"#print {name}")
    return "\n".join(lines) + "\n"


def parse_statements(output: str) -> tuple[str, str] | None:
    """``(lean version, printed declarations)`` after the sentinel line.

    ``None`` when the sentinel or version is missing, nothing was printed,
    or Lean elided part of a term -- two elided terms may differ.
    """
    text = re.sub(r"(?m)^\S+\.lean:\d+:\d+: info: ?", "", output)
    _, found, tail = text.rpartition(f"{STATEMENT_SENTINEL}\n")
    m = re.match(r'"(?P<v>\d+\.\d+[^"\n]*)"\n(?P<body>.*)', tail, re.S)
    if not found or not m:
        return None
    body = m.group("body").strip()
    if not body or "⋯" in body or "[...]" in body:
        return None
    return m.group("v"), body


def kernel_check(challenge: str, files: dict[str, str], workspace: Path, *,
                 timeout: int = 1800, lean_threads: int = 3,
                 run=None, which=None) -> dict:
    """Build ``Submission`` and audit its axioms in a prepared workspace.

    ``run``/``which`` are injectable so the tests can drive both outcomes
    without a Lean toolchain.
    """
    run = run or subprocess.run
    which = which or shutil.which
    lake = which("lake")
    if not lake:
        return {"schema": SCHEMA, "stage": "kernel", "ok": False,
                "inconclusive": True,
                "reasons": ["`lake` is not on PATH -- the kernel stage cannot "
                            "run; this is not a proof failure"]}
    if not (workspace / "lakefile.lean").exists() and not (
            workspace / "lakefile.toml").exists():
        return {"schema": SCHEMA, "stage": "kernel", "ok": False,
                "inconclusive": True,
                "reasons": [f"{workspace}: not a Lake workspace"]}

    decls = scan_top_level(strip_code(challenge))["decls"]
    theorems = [d["full_name"] for d in decls
                if d["kind"] in ("theorem", "lemma") and d["full_name"]]
    if not theorems:
        return {"schema": SCHEMA, "stage": "kernel", "ok": False,
                "inconclusive": True,
                "reasons": ["challenge declares no theorem to audit"]}
    unnamed = [d["kind"] for d in decls if not d["full_name"]]
    if unnamed:
        return {"schema": SCHEMA, "stage": "kernel", "ok": False,
                "inconclusive": True,
                "reasons": [f"challenge has an unnamed `{unnamed[0]}`: its "
                            "elaborated meaning cannot be compared"]}
    queries = statement_queries(decls)

    written: list[Path] = []
    env = dict(os.environ, LEAN_NUM_THREADS=str(int(lean_threads)))
    try:
        for rel, text in sorted(files.items()):
            dest = workspace / rel
            if dest.exists() or dest.is_symlink():
                return {"schema": SCHEMA, "stage": "kernel", "ok": False,
                        "inconclusive": True,
                        "reasons": [f"{dest} already exists -- point --workspace "
                                    "at a scratch Lake project"]}
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text, encoding="utf-8")
            written.append(dest)
        for name, text in (
                (AUDIT_FILE, audit_source(theorems)),
                (STATEMENT_REF_FILE, f"{challenge}\n{queries}"),
                (STATEMENT_SUB_FILE, f"import {SUBMISSION_DIR}\n{queries}")):
            dest = workspace / name
            if dest.exists() or dest.is_symlink():
                return {"schema": SCHEMA, "stage": "kernel", "ok": False,
                        "inconclusive": True,
                        "reasons": [f"{dest} already exists -- scratch "
                                    "workspace required"]}
            dest.write_text(text, encoding="utf-8")
            written.append(dest)

        try:
            build = run([lake, "build", SUBMISSION_DIR], cwd=str(workspace),
                        env=env, timeout=timeout, capture_output=True, text=True)
        except subprocess.TimeoutExpired:
            return _timeout_receipt(timeout)
        if build.returncode != 0:
            return {"schema": SCHEMA, "stage": "kernel", "ok": False,
                    "inconclusive": False, "verdict": "build-failed",
                    "reasons": [f"lake build failed (exit {build.returncode})"],
                    "stderr_tail": (build.stderr or "")[-2000:]}
        try:
            chk = run([lake, "env", "lean", AUDIT_FILE], cwd=str(workspace),
                      env=env, timeout=timeout, capture_output=True, text=True)
        except subprocess.TimeoutExpired:
            return _timeout_receipt(timeout)
        if chk.returncode != 0:
            # An unknown name here is most likely *our* namespace tracking
            # being wrong, not the submission's fault (the static stage
            # already refuses a submission that drops a declaration), so it
            # stays inconclusive rather than becoming a fabricated zero.
            return {"schema": SCHEMA, "stage": "kernel", "ok": False,
                    "inconclusive": True, "verdict": "audit-error",
                    "reasons": [f"axiom audit failed (exit {chk.returncode})"],
                    "stderr_tail": (chk.stderr or "")[-2000:]}
        axioms = parse_axioms(chk.stdout or "")
        if axioms is None:
            return {"schema": SCHEMA, "stage": "kernel", "ok": False,
                    "inconclusive": True,
                    "reasons": ["could not parse `#print axioms` output"]}
        reasons = []
        for name in theorems:
            if name not in axioms:
                reasons.append(f"`{name}` was not audited")
                continue
            extra = [a for a in axioms[name] if a not in ALLOWED_AXIOMS]
            if extra:
                reasons.append(f"`{name}` depends on non-standard axioms "
                               f"{sorted(extra)}")
        if reasons:
            return {"schema": SCHEMA, "stage": "kernel", "ok": False,
                    "inconclusive": False, "verdict": "refused",
                    "reasons": reasons, "axioms": axioms, "theorems": theorems}

        printed = []
        for name in (STATEMENT_REF_FILE, STATEMENT_SUB_FILE):
            try:
                p = run([lake, "env", "lean", name], cwd=str(workspace),
                        env=env, timeout=timeout, capture_output=True, text=True)
            except subprocess.TimeoutExpired:
                return _timeout_receipt(timeout)
            parsed = (parse_statements(p.stdout or "")
                      if p.returncode == 0 else None)
            if parsed is None:
                return {"schema": SCHEMA, "stage": "kernel", "ok": False,
                        "inconclusive": True, "verdict": "statement-error",
                        "reasons": [f"could not print the statements in {name} "
                                    f"(exit {p.returncode})"],
                        "stderr_tail": ((p.stdout or "")
                                        + (p.stderr or ""))[-2000:]}
            printed.append(parsed)
        (version, ref), (_, sub) = printed
        if ref != sub:
            reasons.append("the submission's statements elaborate differently "
                           "from the challenge's")
        return {"schema": SCHEMA, "stage": "kernel", "ok": not reasons,
                "inconclusive": False,
                "verdict": "accepted" if not reasons else "refused",
                "reasons": reasons, "axioms": axioms, "theorems": theorems,
                "lean_version": version,
                "statement_sha256": hashlib.sha256(ref.encode()).hexdigest()}
    finally:
        for p in reversed(written):
            try:
                p.unlink()
            except OSError:
                pass
            try:
                parent = p.parent
                while parent != workspace and parent != parent.parent:
                    parent.rmdir()
                    parent = parent.parent
            except OSError:
                break


# -------------------------------------------------------- grading adapter --

def resolve_challenge(root: Path, task: dict) -> Path:
    """Find a task's challenge file: ``verifier.challenge``, then the id."""
    v = task.get("verifier") or {}
    rel = v.get("challenge")
    if rel:
        p = Path(rel)
        return p if p.is_absolute() else root / p
    tid = str(task.get("task_id", ""))
    for cand in (root / f"{tid}.lean", root / f"{tid.split('/')[-1]}.lean"):
        if cand.exists():
            return cand
    raise LeanUnavailable(f"no challenge file for task {tid!r} under {root}")


def grade(challenge: str, response: str, *, workspace: Path | None = None,
          timeout: int = 1800, allow_tokens: tuple[str, ...] = (),
          allow_imports: tuple[str, ...] = (), run=None,
          which=None, statement_check=None) -> dict:
    """Reward for one rollout: 1.0 only for a kernel-accepted proof *whose
    statement was checked by an authority*.

    Static refusal / unbuildable submission -> ``reward 0.0`` (a real
    failure). Static pass with no kernel -> :class:`LeanUnavailable`.

    A green build plus a clean axiom audit is not enough to pay a reward:
    it cannot show the challenge's statement still elaborates to what it
    did. So ``grade`` pays 1.0 only when ``statement_check(challenge, files,
    workspace)`` returns ``{"ok": True}``, or when ``STATEMENT_AUTHORITY``
    says the kernel stage performs that comparison itself. Otherwise the
    rollout is *ungradable* -- :class:`LeanUnavailable`, never a fabricated
    1.0.
    """
    try:
        files = extract_submission(response)
    except ExtractionError as e:
        return {"schema": SCHEMA, "stage": "extract", "ok": False,
                "reward": 0.0, "verdict": "no-submission", "reasons": [str(e)]}
    st = static_gate(challenge, files, allow_tokens=allow_tokens,
                     allow_imports=allow_imports)
    if not st["ok"]:
        return {"schema": SCHEMA, "stage": "static", "ok": False, "reward": 0.0,
                "verdict": "static-refused", "reasons": st["reasons"],
                "challenge_sha256": st["challenge_sha256"]}
    if workspace is None:
        raise LeanUnavailable("static gate passed but no Lean workspace was "
                              "given -- the proof is unverified, not accepted")
    k = kernel_check(challenge, files, workspace, timeout=timeout, run=run,
                     which=which)
    if k.get("inconclusive"):
        raise LeanUnavailable("; ".join(k["reasons"]))
    if k["ok"] and statement_check is None and not STATEMENT_AUTHORITY:
        raise LeanUnavailable(
            "the kernel accepted the build and the axiom audit, but no "
            "statement authority is configured: a build plus an axiom audit "
            "cannot show that the challenge's statement still elaborates to "
            "what it did (a notation, instance or attribute can change it "
            "while the text stays identical). Pass statement_check=, or wire "
            "the elaborated-statement comparison and flip "
            "STATEMENT_AUTHORITY -- the proof is unverified, not accepted")
    if k["ok"] and statement_check is not None:
        chk = statement_check(challenge, files, workspace)
        ok = isinstance(chk, dict) and chk.get("ok") is True
        if not ok:
            why = (chk.get("reasons") if isinstance(chk, dict) else None) or [
                "the statement check did not accept the submission"]
            return {"schema": SCHEMA, "stage": "statement", "ok": False,
                    "reward": 0.0, "verdict": "statement-mismatch",
                    "reasons": [str(r) for r in why],
                    "challenge_sha256": st["challenge_sha256"]}
    reward = 1.0 if k["ok"] else 0.0
    return {"schema": SCHEMA, "stage": "kernel", "ok": k["ok"], "reward": reward,
            "verdict": k["verdict"], "reasons": k["reasons"],
            "challenge_sha256": st["challenge_sha256"], "axioms": k.get("axioms"),
            "files": st["files"], "theorems": k.get("theorems"),
            "lean_version": k.get("lean_version"),
            "statement_sha256": k.get("statement_sha256")}


def kernel_receipt_problems(receipt, challenge_sha256: str) -> list[str]:
    """Why ``receipt`` is not a valid Lean 4 kernel receipt; [] when it is.

    A reward of 1.0 is a claim; this checks the evidence behind it.
    """
    if not isinstance(receipt, dict):
        return ["no kernel receipt"]
    problems = []
    for key, want in (("schema", SCHEMA), ("stage", "kernel"), ("ok", True),
                      ("verdict", "accepted"),
                      ("challenge_sha256", challenge_sha256)):
        if receipt.get(key) != want:
            problems.append(f"{key} is {receipt.get(key)!r}, not {want!r}")
    if receipt.get("inconclusive"):
        problems.append("receipt is inconclusive")
    version = receipt.get("lean_version")
    if not isinstance(version, str) or not version.startswith("4."):
        problems.append(f"lean_version is {version!r}, not a Lean 4 release")
    if not re.fullmatch(r"[0-9a-f]{64}", str(receipt.get("statement_sha256"))):
        problems.append("the elaborated statements were not compared")
    files = receipt.get("files")
    if not isinstance(files, dict) or SUBMISSION_ROOT not in files:
        problems.append(f"no digest for {SUBMISSION_ROOT}")
    theorems, axioms = receipt.get("theorems"), receipt.get("axioms")
    if not isinstance(theorems, list) or not theorems:
        problems.append("no theorem was checked")
    elif not isinstance(axioms, dict):
        problems.append("no axiom audit")
    else:
        for name in theorems:
            used = axioms.get(name)
            if not isinstance(used, list):
                problems.append(f"`{name}` was not audited")
            elif set(used) - set(ALLOWED_AXIOMS):
                problems.append(f"`{name}` depends on non-standard axioms "
                                f"{sorted(set(used) - set(ALLOWED_AXIOMS))}")
    return problems


def make_verify(root, *, workspace: Path | None = None, timeout: int = 1800,
                allow_tokens: tuple[str, ...] = (),
                allow_imports: tuple[str, ...] = (), record=None,
                statement_check=None):
    """The ``verify(task, response) -> float`` plug-in for gen5 recipes.

    Appends every grade receipt to ``record`` when given; ungradable tasks
    raise :class:`LeanUnavailable` exactly like ``harbor_exec.UngradableTask``.
    ``statement_check`` is forwarded to :func:`grade` -- without a statement
    authority this plug-in cannot pay a reward, by design.
    """
    root = Path(root)

    def verify(task: dict, response: str) -> float:
        challenge = resolve_challenge(root, task).read_text(encoding="utf-8")
        g = grade(challenge, response, workspace=workspace, timeout=timeout,
                  allow_tokens=allow_tokens, allow_imports=allow_imports,
                  statement_check=statement_check)
        if record is not None:
            record.append({"task_id": task.get("task_id"), **g})
        return float(g["reward"])

    return verify


# ------------------------------------------------------------------- CLI ---

def _print(receipt: dict) -> None:
    print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))


def _exit(receipt: dict) -> int:
    if receipt.get("inconclusive"):
        return INCONCLUSIVE
    return 0 if receipt.get("ok") else REFUSE


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("static", "kernel"):
        p = sub.add_parser(name)
        p.add_argument("--challenge", type=Path, required=True)
        p.add_argument("--submission", type=Path, required=True)
        p.add_argument("--allow-token", action="append", default=[])
        p.add_argument("--allow-import", action="append", default=[])
        if name == "kernel":
            p.add_argument("--workspace", type=Path, required=True)
            p.add_argument("--timeout", type=int, default=1800)
            p.add_argument("--lean-threads", type=int, default=3)
    g = sub.add_parser("grade")
    g.add_argument("--challenge", type=Path, required=True)
    g.add_argument("--response", type=Path, required=True)
    g.add_argument("--workspace", type=Path)
    g.add_argument("--timeout", type=int, default=1800)

    a = ap.parse_args(argv)
    try:
        challenge = a.challenge.read_text(encoding="utf-8")
        if a.cmd == "grade":
            try:
                out = grade(challenge, a.response.read_text(encoding="utf-8"),
                            workspace=a.workspace, timeout=a.timeout)
            except LeanUnavailable as e:
                _print({"schema": SCHEMA, "ok": False, "ungradable": True,
                        "error": str(e)})
                return INCONCLUSIVE
            _print(out)
            return 0 if out["reward"] == 1.0 else REFUSE
        files = read_submission(a.submission)
    except (ExtractionError, OSError) as e:
        _print({"schema": SCHEMA, "ok": False, "reasons": [str(e)]})
        return REFUSE

    if a.cmd == "static":
        out = static_gate(challenge, files, allow_tokens=tuple(a.allow_token),
                          allow_imports=tuple(a.allow_import))
    else:
        out = kernel_check(challenge, files, a.workspace, timeout=a.timeout,
                           lean_threads=a.lean_threads)
    _print(out)
    return _exit(out)


if __name__ == "__main__":
    sys.exit(main())
