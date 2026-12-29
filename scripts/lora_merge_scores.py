"""Use the release gate's task registry and leaderboard's scoring for two OptBench suites."""

from __future__ import annotations

from pathlib import Path
from typing import Any

if __package__:
    from . import gen83_compare_and_promote as gate
    from .lora_sweep_leaderboard import _geomean
else:
    import gen83_compare_and_promote as gate
    from lora_sweep_leaderboard import _geomean

WEIGHTS, CONFIG = "adapter_model.safetensors", "adapter_config.json"


def read_run(path: Path) -> dict[str, Any]:
    """Validate both OptBench legs without requiring a release run's other suites."""
    text, receipt_sha = gate._load(path, "eval receipt")
    receipt = gate._object(text)
    family = receipt.get("family")
    gate._require(isinstance(family, str) and bool(family.strip()), "missing model family")
    config_sha = gate._digest(receipt.get("config_sha256"), CONFIG)
    run = gate._load_suites(path, receipt, receipt_sha, gate.PAIRED)
    run.evidence["config_sha256"] = config_sha
    scores = {}
    for suite in gate.PAIRED:
        summary = run.summary[suite]
        scores[suite] = {"passed": summary["passed"], "total": summary["total"],
                         "geomean_speedup": _geomean(run, suite)}
    return {"family": family, "evidence": run.evidence, "scores": scores,
            "outcomes": {suite: run.outcomes(suite) for suite in gate.PAIRED}}


def compare(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Pair two read_run results per OptBench suite; deltas are candidate minus baseline."""
    if candidate["family"] != baseline["family"]:
        raise ValueError(f"family mismatch: {candidate['family']} != {baseline['family']}")
    paired: dict[str, dict[str, Any]] = {}
    for suite in gate.PAIRED:
        cand, base = candidate["outcomes"][suite], baseline["outcomes"][suite]
        paired[suite] = {**gate._compare(cand, base),
                         "delta_geomean_speedup": round(candidate["scores"][suite]["geomean_speedup"]
                                                        - baseline["scores"][suite]["geomean_speedup"], 3),
                         "gained": sorted(task for task in cand if cand[task] and not base[task]),
                         "lost": sorted(task for task in cand if base[task] and not cand[task])}
    return paired
