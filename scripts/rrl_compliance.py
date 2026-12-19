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
"""
from __future__ import annotations

import argparse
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

ATTACHMENT_A_NOTICE = """\
Attachment A — Use Restriction: Researcher Reciprocity for Training Use
(June 9 Researcher Reciprocity License v1.0, verbatim flow-down)

This artifact is a Covered Model (or a Derivative of a Covered Model) under
the June 9 Researcher Reciprocity License v1.0 because it was trained or
improved using Dataset material licensed under that License.

You agree not to use this artifact if it is made available under terms,
policies, technical measures, access rules, account restrictions,
acceptable-use rules, or other conditions that prohibit, penalize, or
materially burden Authorized Researchers (GPU Mode, the dataset maintainers,
dataset contributors, and any researchers or organizations that GPU Mode
designates in writing) from:

1. generating outputs from this artifact;

2. evaluating, auditing, red-teaming, or benchmarking this artifact;

3. comparing this artifact to other systems;

4. publishing research, criticism, measurements, benchmark results, or
   analysis concerning this artifact; or

5. using this artifact to explore, test, or develop their own research
   ideas.

This access must be available on materially equal terms to those offered to
Ordinary Users, subject only to neutral limits that apply equally to
Ordinary Users, such as generally applicable rate limits, payment terms,
safety rules, security rules, and laws.

You may not suspend, ban, throttle, sue, threaten, or otherwise retaliate
against Authorized Researchers solely because they engage in the activities
listed above, provided that their activity complies with generally
applicable law and neutral safety or security rules that are also applied
to Ordinary Users.

Full license text: see LICENSE-RRL.txt in this bundle, or
""" + RRL_LINK + "\n"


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
release directory with `rrl_compliance.py check <dir> --artifact {args.artifact}`.
"""


def bundle(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "NOTICE").write_text(_notice(args))
    (out / "ATTACHMENT-A.txt").write_text(ATTACHMENT_A_NOTICE)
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
    ("CITATIONS.bib", ["kernelbook2025", "kernelbot2025"]),
    ("LICENSE-RRL.txt", ["June 9 Researcher Reciprocity License",
                         "Attachment A"]),
    ("COMPLIANCE.md", ["§4.3", "§5"]),
]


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
    cites = (d / "CITATIONS.bib")
    if cites.is_file() and args.source:
        text = cites.read_text()
        for s in args.source:
            key = "kernelbook" if s == "kernelbook" else "kernelbot"
            if key not in text:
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
