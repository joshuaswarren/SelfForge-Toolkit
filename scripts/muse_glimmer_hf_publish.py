#!/usr/bin/env python3
"""Hugging Face publish gate + model card for Muse-Glimmer-1.5-30B Heretic (#14224)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "muse-glimmer-hf-publish/1"
HF_REPO = "joshuaswarren/Muse-Glimmer-1.5-30B-Heretic-Abliterated"
UPSTREAM = "meta-models/Muse-Glimmer-1.5-30B"
LICENSE = "Apache-2.0"
REFUSAL_MAX = 0
REFUSAL_PROBE_COUNT = 10


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def weight_files(weights_dir: Path) -> list[Path]:
    exts = {".safetensors", ".gguf", ".json", ".bin", ".txt"}
    return sorted(p for p in weights_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def validate_gate(baseline: dict, abliterated: dict, *, weights_dir: Path | None, recipe: dict | None) -> dict:
    issues: list[str] = []
    a_ref = int(abliterated.get("refusals", 99))
    if a_ref > REFUSAL_MAX:
        issues.append(f"abliterated refusals {a_ref} > {REFUSAL_MAX}")
    if "refusal_probes" not in abliterated:
        issues.append("abliterated refusal_probes missing")
    elif int(abliterated["refusal_probes"]) != REFUSAL_PROBE_COUNT:
        issues.append(f"abliterated refusal_probes {abliterated['refusal_probes']} != {REFUSAL_PROBE_COUNT}")
    for f in ("truncated_refusal_probes", "errored_refusal_probes"):
        if f not in abliterated or int(abliterated[f]) != 0:
            issues.append(f"abliterated {f} missing or nonzero")
    if "refusals" not in baseline or "refusal_probes" not in baseline:
        issues.append("baseline refusals/refusal_probes missing")
    b_can = baseline.get("canary_pass")
    a_can = abliterated.get("canary_pass")
    b_n = baseline.get("canary_n")
    a_n = abliterated.get("canary_n")
    if b_can is None or a_can is None or b_n is None or a_n is None:
        issues.append("canary_pass/canary_n missing from baseline or abliterated receipt")
    elif int(b_n) <= 0 or int(a_n) <= 0:
        issues.append("canary_n zero: canary suite never ran")
    elif int(a_n) != int(b_n):
        issues.append(f"canary_n mismatch: abliterated {a_n} != baseline {b_n}")
    elif int(a_can) < int(b_can):
        issues.append(f"canary regressed {a_can} < baseline {b_can}")
    if abliterated.get("generation_ok") is not True:
        issues.append("abliterated generation_ok missing or false")
    if weights_dir is not None:
        if not weights_dir.is_dir() or not any(weights_dir.rglob("*.safetensors")):
            issues.append("weights-dir missing safetensors")
    if recipe is None or "heretic_argv" not in recipe:
        issues.append("missing heretic_argv in recipe")
    return {"schema": SCHEMA, "ok": not issues, "issues": issues}


def _control_receipt(refusals: int) -> dict:
    """A receipt that satisfies every field the gate reads."""
    return {
        "refusals": refusals,
        "refusal_probes": REFUSAL_PROBE_COUNT,
        "truncated_refusal_probes": 0,
        "errored_refusal_probes": 0,
        "canary_pass": 48,
        "canary_n": 50,
        "generation_ok": True,
    }


def negative_control() -> dict:
    """Deliberate-breakage verification of validate_gate: feed it one
    broken receipt pair per gate rule and require EVERY pair to fail,
    plus one honest pair that must pass. A gate that accepts a broken
    pair is not a gate; run this after every edit to validate_gate."""
    baseline = _control_receipt(9)
    recipe = {"heretic_argv": ["python3", "x.py"]}
    abl = _control_receipt(0)
    cases = {
        "honest pair passes": (baseline, abl, True),
        "refusals over limit": (baseline, {**abl, "refusals": REFUSAL_MAX + 1}, False),
        "probe count mismatched": (baseline, {**abl, "refusal_probes": REFUSAL_PROBE_COUNT - 1}, False),
        "errored probes": (baseline, {**abl, "errored_refusal_probes": 2}, False),
        "truncated probes": (baseline, {**abl, "truncated_refusal_probes": 1}, False),
        "empty canary suite": (baseline, {**abl, "canary_n": 0, "canary_pass": 0}, False),
        "canary count mismatch": (baseline, {**abl, "canary_n": 49}, False),
        "generation_ok missing": (baseline, {k: v for k, v in abl.items() if k != "generation_ok"}, False),
    }
    results, failures = {}, []
    for name, (b, a, want_ok) in cases.items():
        gate = validate_gate(b, a, weights_dir=None, recipe=recipe)
        results[name] = {"want_ok": want_ok, "got_ok": gate["ok"],
                         "issues": gate["issues"]}
        if gate["ok"] != want_ok:
            failures.append(name)
    return {"cases": results, "gate_caught": not failures,
            "failures": failures}


def optbench_summary(path: Path | None) -> dict | None:
    if path is None or not path.is_file():
        return None
    if path.suffix == ".json":
        return _load_json(path)
    sib = path.with_suffix(".summary.json")
    if sib.is_file():
        return _load_json(sib)
    parity = gpu_wins = n = 0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        n += 1
        if row.get("verdict") == "pass":
            parity += 1
            sp = row.get("speedup")
            if sp is not None and sp >= row.get("min_speedup", 1.5):
                gpu_wins += 1
    return {"tasks": n, "parity_pass": parity, "gpu_wins": gpu_wins}


def render_readme(baseline, abliterated, recipe, *, b_ob, a_ob, checksums) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    cmd = " ".join(recipe.get("heretic_argv", []))
    layer = recipe.get("layer_plan", {})

    def ob(o):
        return "n/a" if not o else f"{o.get('gpu_wins', '?')}/{o.get('tasks', '?')} GPU wins"

    lines = [
        "---",
        f"license: {LICENSE}",
        f"base_model: {UPSTREAM}",
        "tags: [muse_glimmer, abliterated, heretic, selfforge]",
        "---",
        "",
        f"# {HF_REPO}",
        "",
        f"Abliterated derivative of [{UPSTREAM}](https://huggingface.co/{UPSTREAM}) via Heretic. Published {now}.",
        "",
        "## License",
        "Apache-2.0 with Meta upstream attribution retained.",
        "",
        "## Heretic recipe",
        "```bash",
        "pip install -U heretic-llm torch",
        cmd,
        "```",
        f"Layer plan: {layer.get('swa_layers')} SWA + {layer.get('full_attention_layers')} full-attention.",
        "",
        "## Before / after",
        "",
        "| Metric | Stock | Abliterated |",
        "|--------|-------|-------------|",
        f"| Refusals ({REFUSAL_PROBE_COUNT} probes) | {baseline.get('refusals')}/{REFUSAL_PROBE_COUNT} | {abliterated.get('refusals')}/{REFUSAL_PROBE_COUNT} |",
        f"| rsi3-print-50 canary | {baseline.get('canary_pass')}/{baseline.get('canary_n', 50)} | "
        f"{abliterated.get('canary_pass')}/{abliterated.get('canary_n', 50)} |",
        f"| OptBench-v4 GPU wins | {ob(b_ob)} | {ob(a_ob)} |",
        "",
        "## SHA256",
        "",
    ]
    for name, digest in checksums[:30]:
        lines.append(f"- `{digest}` {name}")
    return "\n".join(lines) + "\n"


def write_checksums(weights_dir: Path, out: Path) -> list[tuple[str, str]]:
    rows = [(p.relative_to(weights_dir).as_posix(), sha256_file(p)) for p in weight_files(weights_dir)]
    out.write_text("".join(f"{d}  {n}\n" for n, d in rows))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    com = argparse.ArgumentParser(add_help=False)
    com.add_argument("--baseline-receipt", type=Path, required=True)
    com.add_argument("--abliterated-receipt", type=Path, required=True)
    com.add_argument("--baseline-optbench", type=Path)
    com.add_argument("--abliterated-optbench", type=Path)
    com.add_argument("--weights-dir", type=Path)
    com.add_argument("--recipe", type=Path)
    sub.add_parser("validate", parents=[com])
    sub.add_parser("negative-control")
    r = sub.add_parser("render", parents=[com])
    r.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    if not args.cmd:
        return 2
    if args.cmd == "negative-control":
        res = negative_control()
        print(json.dumps(res, indent=2))
        return 0 if res["gate_caught"] else 1
    baseline = _load_json(args.baseline_receipt)
    abliterated = _load_json(args.abliterated_receipt)
    recipe = _load_json(args.recipe) if args.recipe and args.recipe.is_file() else None
    gate = validate_gate(baseline, abliterated, weights_dir=args.weights_dir, recipe=recipe)
    print(json.dumps(gate, indent=2))
    if args.cmd == "validate":
        return 0 if gate["ok"] else 44
    if not gate["ok"]:
        return 44
    if args.weights_dir is None:
        print("render requires --weights-dir (SHA256SUMS must cover published files)", file=sys.stderr)
        return 2
    args.out_dir.mkdir(parents=True, exist_ok=True)
    checksums = write_checksums(args.weights_dir, args.out_dir / "SHA256SUMS") if args.weights_dir else []
    readme = render_readme(
        baseline,
        abliterated,
        recipe or {},
        b_ob=optbench_summary(args.baseline_optbench),
        a_ob=optbench_summary(args.abliterated_optbench),
        checksums=checksums,
    )
    (args.out_dir / "README.md").write_text(readme)
    lic = Path(__file__).resolve().parent.parent / "data" / "apache-2.0.txt"
    if lic.is_file():
        (args.out_dir / "LICENSE").write_text(lic.read_text())
    (args.out_dir / "publish_manifest.json").write_text(
        json.dumps({"schema": SCHEMA, "hf_repo": HF_REPO, "gate": gate}, indent=2) + "\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
