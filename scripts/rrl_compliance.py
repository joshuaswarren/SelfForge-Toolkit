#!/usr/bin/env python3
"""June 9 Researcher Reciprocity License v1.0 compliance bundler.

GPUMODE/KernelBook and GPUMODE/kernelbot-data are both under the RRL v1.0
(data/researcher-reciprocity-license-1.0.txt). The license requires:

  §4.1  recipients of the Dataset or Derivatives get the License or a link
  §4.3  reasonable attribution to GPU Mode + dataset name + link + citation
  §4.4  modified files/datasets carry a prominent changed notice
  §5    for Training Use: Attachment A must be an enforceable provision in
        the terms governing any Covered Model, and subsequent users must be
        told the Covered Model is subject to Attachment A

This tool emits the compliance bundle for two artifact classes:

  --artifact dataset   a published training dataset derived from the GPU
                       Mode corpora (gets NOTICE + full RRL LICENSE +
                       ATTACHMENT-A.txt + CITATIONS.bib + COMPLIANCE.md)
  --artifact weights   an Apache-2.0 SelfForge weight release that is a
                       Covered Model (gets NOTICE + Apache-2.0 LICENSE +
                       ATTACHMENT-A.txt + CITATIONS.bib + COMPLIANCE.md;
                       NOTICE states the Attachment-A flow-down)

CLI:
  rrl_compliance.py bundle --out DIR --artifact {dataset|weights}
      --name NAME --source kernelbook [--source kernelbot-data]
      [--changed "what we changed"]
  rrl_compliance.py check DIR --artifact {dataset|weights}
      [--source kernelbook [--source kernelbot-data]]
      (without --source the bundle's own COMPLIANCE.md Sources line is
      used; when neither exists the citation check fails closed)
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RRL_TEXT = REPO / "data" / "researcher-reciprocity-license-1.0.txt"
APACHE_TEXT = REPO / "data" / "apache-2.0.txt"

RRL_LINK = ("https://huggingface.co/datasets/GPUMODE/KernelBook"
            "/resolve/main/LICENSE")

SOURCES = {
    "kernelbook": {
        "name": "KernelBook (GPUMODE/KernelBook)",
        "url": "https://huggingface.co/datasets/GPUMODE/KernelBook",
        "cite": """@software{kernelbook2025,
    title={KernelBook},
    author={Paliskara, Sahan and Saroufim, Mark},
    year={2025},
    month={5},
    url={https://huggingface.co/datasets/GPUMODE/KernelBook},
}""",
    },
    "kernelbot-data": {
        "name": "KernelBot competition data (GPUMODE/kernelbot-data)",
        "url": "https://huggingface.co/datasets/GPUMODE/kernelbot-data",
        "cite": """@inproceedings{kernelbot2025,
  title={KernelBot: A Competition Platform for Writing Heterogeneous {GPU} Code},
  author={Alex L Zhang and Matej Sirovatka and Erik Schultheis and Benjamin Horowitz and Mark Saroufim},
  booktitle={Championing Open-source DEvelopment in ML Workshop @ ICML25},
  year={2025},
  url={https://openreview.net/forum?id=bq9U4dmuyJ}
}""",
    },
}

def attachment_a_verbatim() -> str:
    """The actual Attachment A section, verbatim from the bundled license
    text (data/researcher-reciprocity-license-1.0.txt) — it runs to the end
    of the document."""
    text = RRL_TEXT.read_text()
    marker = "\nAttachment A\n"
    if marker not in text:
        raise RuntimeError("LICENSE-RRL text has no 'Attachment A' section")
    return "Attachment A\n" + text.rsplit(marker, 1)[1].strip() + "\n"


ATTACHMENT_A_PREAMBLE = """\
This file carries the Attachment A use restriction of the June 9 Researcher
Reciprocity License v1.0 as an enforceable provision (§5 flow-down): the
artifact this bundle ships with is a Covered Model (or a Derivative of a
Covered Model), or a Derivative of the Dataset, because it was trained or
improved using Dataset material licensed under that License.

The verbatim Attachment A text follows the rule line. Explanatory note:
"Authorized Researchers" are GPU Mode, the dataset maintainers, dataset
contributors, and any researchers or organizations GPU Mode designates in
writing; they must be able to generate, evaluate, benchmark, compare, and
publish about this artifact on materially equal terms to Ordinary Users.

""" + "-" * 72 + "\n\n"


def attachment_a_notice() -> str:
    return (ATTACHMENT_A_PREAMBLE + attachment_a_verbatim()
            + "\nFull license text: see LICENSE-RRL.txt in this bundle, or\n"
            + RRL_LINK + "\n")


def _notice(args) -> str:
    srcs = [SOURCES[s] for s in args.source]
    lines = [
        f"{args.name}",
        "=" * len(args.name),
        "",
        "This artifact contains or was produced with Training Use of GPU Mode",
        "dataset material licensed under the June 9 Researcher Reciprocity",
        "License v1.0:",
        "",
    ]
    for s in srcs:
        lines.append(f"  - {s['name']}")
        lines.append(f"      {s['url']}")
    lines += [
        "",
        f"License: {RRL_LINK}",
        "",
        "Attribution (required by §4.3): GPU Mode and the dataset",
        "contributors. Please cite the source dataset(s) — see",
        "CITATIONS.bib.",
        "",
    ]
    if args.artifact == "weights":
        lines += [
            "Attachment A flow-down (required by §5): this model is a",
            "Covered Model under the June 9 Researcher Reciprocity License",
            "v1.0. Use and distribution of this model are subject to",
            "Attachment A — Researcher Reciprocity for Training Use —",
            "reproduced in ATTACHMENT-A.txt. Do not offer this model under",
            "terms that bar Authorized Researchers from generating,",
            "evaluating, benchmarking, comparing, or publishing on",
            "materially equal terms to ordinary users.",
            "",
        ]
    else:
        lines += [
            "This dataset is a Derivative of the Dataset under the June 9",
            "Researcher Reciprocity License v1.0. It remains subject to that",
            "License, including the Attachment A use restriction; see",
            "LICENSE-RRL.txt and ATTACHMENT-A.txt.",
            "",
        ]
    if args.changed:
        lines += [
            "Modified-file notice (required by §4.4):",
            f"  {args.changed}",
            "",
        ]
    return "\n".join(lines)


def _compliance_md(args) -> str:
    rows = [
        "| Requirement | Where satisfied |",
        "|---|---|",
        "| §4.1 license or link to recipients | `LICENSE-RRL.txt` + link in `NOTICE` |",
        "| §4.3 attribution (name, link, citation) | `NOTICE` + `CITATIONS.bib` |",
        "| §4.4 changed-files notice | `NOTICE` (--changed text) |",
        "| §5 Attachment-A enforceable provision + notice | `ATTACHMENT-A.txt` + `NOTICE` |",
    ]
    lic = "Apache-2.0 + Attachment A flow-down" if args.artifact == "weights" \
        else "June 9 Researcher Reciprocity License v1.0"
    return f"""# RRL v1.0 compliance bundle — {args.name}

Artifact type: `{args.artifact}`  ·  License stance: {lic}
Sources: {", ".join(args.source)}

{chr(10).join(rows)}

Generated by `scripts/rrl_compliance.py`. Regenerate or audit an existing
release directory with `rrl_compliance.py check <dir> --artifact
{args.artifact}{"".join(f" --source {s}" for s in args.source)}`.
"""


def bundle(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "NOTICE").write_text(_notice(args))
    (out / "ATTACHMENT-A.txt").write_text(attachment_a_notice())
    (out / "CITATIONS.bib").write_text(
        "\n\n".join(SOURCES[s]["cite"] for s in args.source) + "\n")
    (out / "COMPLIANCE.md").write_text(_compliance_md(args))
    if args.artifact == "weights":
        (out / "LICENSE").write_text(APACHE_TEXT.read_text())
        (out / "LICENSE-RRL.txt").write_text(RRL_TEXT.read_text())
    else:
        (out / "LICENSE-RRL.txt").write_text(RRL_TEXT.read_text())
        (out / "LICENSE").write_text(
            "This dataset is distributed under the June 9 Researcher "
            "Reciprocity License v1.0.\n\nSee LICENSE-RRL.txt for the full "
            "text, or " + RRL_LINK + "\n")
    print(f"bundle written to {out}/: "
          f"NOTICE, LICENSE, LICENSE-RRL.txt, ATTACHMENT-A.txt, "
          f"CITATIONS.bib, COMPLIANCE.md")
    return 0


_REQUIRED = [
    ("NOTICE", ["GPU Mode", "Researcher Reciprocity",
                "huggingface.co/datasets/GPUMODE"]),
    ("ATTACHMENT-A.txt", ["Authorized Researchers", "Ordinary Users",
                          "generating outputs", "benchmark"]),
    ("CITATIONS.bib", ["@"]),
    ("LICENSE-RRL.txt", ["June 9 Researcher Reciprocity License",
                         "Attachment A"]),
    ("COMPLIANCE.md", ["§4.3", "§5"]),
]


_CITE_KEYS = {"kernelbook": "kernelbook2025",
              "kernelbot-data": "kernelbot2025"}

# Bibliographic record headers: @type{ or @type(. Every complete record —
# header through its matching close bracket — is consumed before the next
# header is scanned, so text inside directive bodies (@comment{…}) and
# field values (note={see @x{key}}) can never contribute entry keys.
_BIB_HEADER = re.compile(r"@\s*([A-Za-z]+)\s*([{(])")
_BIB_CLOSE = {"{": "}", "(": ")"}
_BIB_KEY = re.compile(r"\s*([^\s,)}]+)")
_BIB_DIRECTIVES = frozenset(("comment", "preamble", "string"))


def _record_close(text: str, open_i: int, field_strings: bool = True) -> int:
    """Index of the bracket that closes the record whose opener sits at
    ``open_i``, or -1 when the record never closes. ``{...}`` groups and
    ``"..."`` field strings are opaque: brackets inside them are text, and
    a ``"`` inside braces is a TeX accent, never a string boundary.
    ``field_strings`` is False for comment records — a comment body is
    prose, so its quotes are literal."""
    opener, close = text[open_i], _BIB_CLOSE[text[open_i]]
    depth = 1
    j = open_i + 1
    while j < len(text):
        c = text[j]
        if field_strings and c == '"' and depth == 1:
            # A field-string opener. Inside it braces may nest and a "
            # wrapped in them is literal (TeX accent); the string ends at
            # the next " outside braces.
            j += 1
            inner = 0
            while j < len(text):
                k = text[j]
                j += 1
                if k == '"' and inner == 0:
                    break
                elif k == "{":
                    inner += 1
                elif k == "}":
                    inner = max(inner - 1, 0)
            continue
        elif c == "{":
            # Opaque braced group (field value): brackets and quotes
            # inside are all text.
            brace_depth = 1
            j += 1
            while j < len(text) and brace_depth:
                if text[j] == "{":
                    brace_depth += 1
                elif text[j] == "}":
                    brace_depth -= 1
                j += 1
            continue
        elif c == opener:
            depth += 1
        elif c == close:
            depth -= 1
            if depth == 0:
                return j
        j += 1
    return -1


def _bib_entry_keys(text: str) -> set[str]:
    keys: set[str] = set()
    pos = 0
    while True:
        m = _BIB_HEADER.search(text, pos)
        if m is None:
            return keys
        entry_type = m.group(1)
        open_i = m.end() - 1
        end = _record_close(
            text, open_i, field_strings=entry_type.lower() != "comment")
        if end < 0:
            # An unterminated record consumes to the end of the text and
            # donates nothing — not even its key.
            return keys
        if entry_type.lower() not in _BIB_DIRECTIVES:
            k = _BIB_KEY.match(text, open_i + 1, end)
            if k:
                keys.add(k.group(1))
        pos = end + 1


def _declared_sources(d: Path) -> list[str] | None:
    """The source list the bundle itself declares in COMPLIANCE.md, or
    None when the directory does not carry a parseable Sources line."""
    p = d / "COMPLIANCE.md"
    if not p.is_file():
        return None
    m = re.search(r"^Sources:\s*(.+?)\s*$",
                  p.read_text(errors="replace"), re.M)
    if not m:
        return None
    return [s.strip() for s in m.group(1).split(",") if s.strip()]


def check(args) -> int:
    d = Path(args.dir)
    failures = []
    reqs = list(_REQUIRED)
    if args.artifact == "weights":
        reqs.append(("LICENSE", ["Apache"]))
        reqs.append(("NOTICE", ["Covered Model", "Attachment A"]))
    else:
        reqs.append(("LICENSE", ["Reciprocity"]))
    seen = {}
    for fname, needles in reqs:
        seen.setdefault(fname, []).extend(needles)
    for fname, needles in seen.items():
        p = d / fname
        if not p.is_file():
            failures.append(f"missing {fname}")
            continue
        text = p.read_text(errors="replace")
        for n in needles:
            if n not in text:
                failures.append(f"{fname}: missing required content {n!r}")
    # Citations are always checked — never vacuously. The source list comes
    # from --source, or from the bundle's own COMPLIANCE.md declaration when
    # the flag is absent; neither present means the check cannot prove the
    # attribution requirement, which fails closed.
    declared = _declared_sources(d)
    sources = args.source if args.source else declared
    if args.source and declared is not None \
            and sorted(args.source) != sorted(declared):
        failures.append(
            f"--source {sorted(args.source)} disagrees with the bundle's "
            f"declared Sources: {sorted(declared)}")
    if not sources:
        failures.append(
            "cannot verify citations: pass --source or ship a COMPLIANCE.md "
            "'Sources:' line naming them")
    else:
        cites = d / "CITATIONS.bib"
        text = cites.read_text() if cites.is_file() else ""
        keys = _bib_entry_keys(text)
        for s in sources:
            key = _CITE_KEYS.get(s)
            if key is None:
                failures.append(f"unknown declared source {s!r}")
            elif key not in keys:
                failures.append(f"CITATIONS.bib: no citation for {s}")
    if failures:
        for f in failures:
            print(f"FAIL {f}", file=sys.stderr)
        return 1
    print(f"check OK: {d} satisfies RRL v1.0 bundle requirements "
          f"({args.artifact})")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("bundle")
    p.add_argument("--out", required=True)
    p.add_argument("--artifact", choices=["dataset", "weights"],
                   required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--source", action="append",
                   choices=sorted(SOURCES), required=True)
    p.add_argument("--changed", default="",
                   help="short description of modifications (§4.4)")
    p.set_defaults(func=bundle)

    p = sub.add_parser("check")
    p.add_argument("dir")
    p.add_argument("--artifact", choices=["dataset", "weights"],
                   required=True)
    p.add_argument("--source", action="append", choices=sorted(SOURCES))
    p.set_defaults(func=check)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
