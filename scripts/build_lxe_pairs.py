#!/usr/bin/env python3
"""build_lxe_pairs.py -- #14409 lxe/inference-optimization -> Gen-7 pairs corpus.

Harvests the lxe/inference-optimization technique corpus
(`techniques/<category>/<id>.md`, YAML frontmatter + `##` sections) into
flat SFT pairs that scripts/prepare_corpus.py already understands
({"prompt": str, "response": str}, with id/topic/tags/sources metadata in
the specialist-pair shape).

One pair per technique. The response is deterministic EXTRACTION, never
generation: frontmatter `summary` + the opening of `## What it does` +
`## How it works`, plus `projects[].result` measurements when present.
Pairs are emitted sorted by (category, id) so the output file has a
stable sha256 for a fixed input tree.

Usage:
    python3 scripts/build_lxe_pairs.py                      # writes data file
    python3 scripts/build_lxe_pairs.py --dry-run            # report only
    python3 scripts/build_lxe_pairs.py --check              # exit 1 if the data file is stale
    python3 scripts/build_lxe_pairs.py --src ~/src/inference-optimization
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

PAIR_SCHEMA = "lxe-inference-technique-pair/1"
DEFAULT_SRC = Path.home() / "src" / "inference-optimization"
DEFAULT_OUT = (
    Path(__file__).resolve().parent.parent
    / "data" / "lxe_inference_techniques_pairs.jsonl"
)

REQUIRED_FM = ("id", "name", "category", "summary")
RESPONSE_CAP = 2400
MIN_RESPONSE_CHARS = 48

# Pinned upstream input and the digest of the committed output. The
# lxe-corpus CI job fetches UPSTREAM_REPO@UPSTREAM_REV and runs `--check`,
# and the test suite asserts COMMITTED_SHA256, so a shipped response
# cannot be edited without regenerating here and bumping both pins.
UPSTREAM_REPO = "lxe/inference-optimization"
UPSTREAM_REV = "e6a8d73bf162e5d5bbd0a74477cf19b8baef6278"
COMMITTED_SHA256 = "f825beb45f84d2ec6615d937aa4cbca76bd78a0e13a25a2f95621eba79aead08"

# Section headers to draw response body from, in order. Extraction stops
# at the next `## ` header; missing sections are skipped, not invented.
BODY_SECTIONS = ("What it does", "How it works")

PROMPT_TEMPLATES = (
    "Explain the {name} technique ({category}): what it does, how it works, "
    "and where it applies.",
    "On {hw_or_models}, what does the {name} technique do and how does it work?",
    "Describe the mechanism and applicability of {name} ({category}).",
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def split_frontmatter(text: str, path: Path) -> tuple[dict, str]:
    if not text.startswith("---"):
        raise ValueError(f"{path}: no frontmatter block")
    end = text.find("\n---", 3)
    if end < 0:
        raise ValueError(f"{path}: unterminated frontmatter")
    fm = yaml.safe_load(text[3:end])
    if not isinstance(fm, dict):
        raise ValueError(f"{path}: frontmatter is not a mapping")
    body = text[end + 4:].lstrip("\n")
    return fm, body


def section_text(body: str, title: str) -> str:
    """Opening prose of `## <title>` up to the next `## ` header."""
    marker = f"## {title}"
    i = body.find(marker)
    if i < 0:
        return ""
    rest = body[i + len(marker):]
    nxt = rest.find("\n## ")
    return rest[:nxt if nxt >= 0 else None].strip()


def clip(text: str, cap: int) -> str:
    if len(text) <= cap:
        return text
    cut = text[:cap].rsplit("\n\n", 1)[0]
    return (cut if len(cut) > cap // 2 else text[:cap]).rstrip() + " …"


def first_of(values) -> str:
    return str(values[0]) if isinstance(values, list) and values else ""


def build_pair(fm: dict, body: str, rel: str, idx: int) -> dict:
    tid = str(fm["id"]).strip()
    category = str(fm["category"]).strip()
    name = str(fm["name"]).strip()
    hw = first_of(fm.get("hardware"))
    models = first_of(fm.get("models"))
    where = hw or models or "the target hardware"

    chunks = [str(fm["summary"]).strip()]
    for title in BODY_SECTIONS:
        t = section_text(body, title)
        if t:
            chunks.append(t)

    measured = []
    for proj in fm.get("projects") or []:
        if isinstance(proj, dict) and proj.get("result"):
            measured.append(f"{proj.get('project', '?')}: {proj['result']}")
    if measured:
        chunks.append("Measured: " + "; ".join(measured))

    response = clip("\n\n".join(chunks), RESPONSE_CAP)
    if len(response) < MIN_RESPONSE_CHARS:
        raise ValueError(f"{rel}: response too short ({len(response)} chars)")

    prompt = PROMPT_TEMPLATES[idx % len(PROMPT_TEMPLATES)].format(
        name=name, category=category, hw_or_models=where)

    tags = [category]
    for c in fm.get("secondary_categories") or []:
        tags.append(str(c))
    if fm.get("bottleneck"):
        tags.append(f"bottleneck:{fm['bottleneck']}")

    sources = [f"lxe/inference-optimization:techniques/{rel}"]
    lin = fm.get("lineage") or {}
    for url in (lin.get("source_urls") if isinstance(lin, dict) else None) or []:
        sources.append(str(url))

    return {
        "schema": PAIR_SCHEMA,
        "id": f"{category}/{tid}",
        "topic": category,
        "tags": tags,
        "sources": sources,
        "prompt": prompt,
        "response": response,
    }


def load_pairs(src: Path) -> tuple[list[dict], list[str]]:
    tech_root = src / "techniques"
    if not tech_root.is_dir():
        raise SystemExit(f"no techniques/ under {src}")
    pairs, skipped = [], []
    files = sorted(
        p for p in tech_root.glob("*/*.md") if p.name != "README.md")
    for idx, f in enumerate(files):
        rel = f.relative_to(tech_root).as_posix()
        try:
            fm, body = split_frontmatter(f.read_text(), f)
            missing = [k for k in REQUIRED_FM if not fm.get(k)]
            if missing:
                skipped.append(f"{rel}: missing {missing}")
                continue
            pairs.append(build_pair(fm, body, rel, idx))
        except (ValueError, yaml.YAMLError) as e:
            skipped.append(f"{rel}: {e}")
    seen = set()
    for p in pairs:
        if p["id"] in seen:
            raise SystemExit(f"duplicate pair id {p['id']}")
        seen.add(p["id"])
    return pairs, skipped


def render(pairs: list[dict]) -> str:
    return "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs)


def report(pairs: list[dict], skipped: list[str], out: Path | None) -> dict:
    by_topic: dict[str, int] = {}
    for p in pairs:
        by_topic[p["topic"]] = by_topic.get(p["topic"], 0) + 1
    rep = {
        "schema": "lxe-inference-techniques-pairs-report/1",
        "pair_count": len(pairs),
        "skipped": skipped,
        "by_topic": dict(sorted(by_topic.items())),
    }
    if out is not None and out.exists():
        rep["out"] = str(out)
        rep["sha256"] = sha256_file(out)
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check", action="store_true",
                    help="compare a rebuild against --out; write nothing, exit 1 on drift")
    args = ap.parse_args()

    pairs, skipped = load_pairs(args.src)
    if args.check:
        stale = (not args.out.exists()
                 or args.out.read_text(encoding="utf-8") != render(pairs))
        print(f"{args.out}: {'STALE - re-run without --check' if stale else 'up to date'}")
        return 1 if stale or skipped else 0
    if not args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(render(pairs), encoding="utf-8")
    print(json.dumps(report(pairs, skipped, args.out), indent=2))
    return 0 if pairs else 1


if __name__ == "__main__":
    raise SystemExit(main())
