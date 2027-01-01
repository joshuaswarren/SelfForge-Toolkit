#!/usr/bin/env python3
"""G43 scheduled training-trigger dry run: Colab G4 plus Fireworks promo gate.

This runner is safe for CI and for a local scheduler: it uses no GPU, no cloud
credentials, and no network. It really invokes the Colab G4 notebook driver,
whose own dry run rehearses the Gen-6 training pipeline, then dispatches the
Fireworks API-client factory call against an offline recording service and
checks the release gate against the exclusive 2027-01-07 00:00 UTC promo
cutoff. The JSON and text artifacts it writes are the scheduler receipt.
"""
from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from selfforge import fireworks_594b, fireworks_free, rsi  # noqa: E402
import promote_flagship  # noqa: E402

FREE_TEACHER = fireworks_594b.MODEL
SCHEMA = "selfforge-g43-training-trigger-dryrun/1"


class Evidence:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.failures: list[str] = []

    def log(self, message: str) -> None:
        line = f"[g43-dry-run] {message}"
        self.lines.append(line)
        print(line)

    def check(self, ok: bool, message: str) -> None:
        if ok:
            self.log(f"PASS: {message}")
        else:
            self.failures.append(message)
            self.log(f"FAIL: {message}")


def write_pipeline_fixture(root: Path) -> tuple[Path, Path, Path]:
    corpus = root / "corpus"
    corpus.mkdir(parents=True)
    train_row = {
        "prompt": "Write a Python factorial function.",
        "response": "Use math.factorial or a loop.",
    }
    (corpus / "train.jsonl").write_text(json.dumps(train_row) + "\n")
    rl_row = {"prompt": "Return the output of print(2 + 2).", "answer": "4"}
    (corpus / "rl_prompts.jsonl").write_text(json.dumps(rl_row) + "\n")
    gate = root / "ttsp-gate.json"
    gate.write_text("{}\n")
    work = root / "work"
    return corpus, gate, work


def invoke_colab_g4(workspace: Path, evidence: Evidence) -> dict:
    corpus, gate, work = write_pipeline_fixture(workspace)
    driver = ROOT / "scripts" / "colab_g4_notebook.py"
    cmd = [
        sys.executable,
        str(driver),
        "--dry-run",
        "--ttsp-gate",
        str(gate),
        "--corpus",
        str(corpus),
        "--work-root",
        str(work),
        "--model",
        "SelfForge-35B",
        "--skip-gpu-check",
        "--allow-root-disk",
        "--disk-need-gb",
        "0",
        "--no-upload",
        "--no-gguf",
        "--paid-fallback-usd",
        "0",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    output = proc.stdout + proc.stderr
    for line in proc.stdout.splitlines():
        evidence.log(f"colab-g4 stdout: {line}")
    for line in proc.stderr.splitlines():
        evidence.log(f"colab-g4 stderr: {line}")

    evidence.check(proc.returncode == 0, "Colab G4 notebook driver completed the training-pipeline dry run")
    evidence.check(
        "notebook invoking training pipeline" in output,
        "Colab G4 notebook driver invoked the training pipeline entry point",
    )
    evidence.check(
        "stage1_sft" in output and "stage2_rl" in output,
        "training-pipeline dry run included Stage-1 SFT and Stage-2 RL",
    )
    evidence.check(
        "--paid-fallback-usd 0" in output,
        "Colab G4 trigger forwarded the exact $0 paid-fallback declaration",
    )
    return {
        "backend": "colab-g4",
        "notebook_driver": "scripts/colab_g4_notebook.py",
        "invoked": True,
        "argv": cmd,
        "returncode": proc.returncode,
        "dry_run": True,
        "output": output,
    }


class _DryRunTrainer:
    """Offers the two training calls the real free-tier trainer exposes."""

    def forward_backward(self, *_args, **_kwargs) -> None:
        raise AssertionError("dry run must not execute training payloads")

    def optim_step(self, *_args, **_kwargs) -> None:
        raise AssertionError("dry run must not execute training payloads")


class _DryRunService:
    """Stands in for FiretitanServiceClient without importing the SDK."""

    def __init__(self) -> None:
        self.create_kwargs: dict[str, object] | None = None
        self.trainer = _DryRunTrainer()

    def create_lora_training_client(self, **kwargs):
        self.create_kwargs = kwargs
        return self.trainer


def fireworks_request_scenarios(evidence: Evidence) -> list[dict]:
    config = fireworks_594b.load_config()
    scenarios = []
    end = fireworks_free.FIREWORKS_FREE_PROMO_END
    for label, day in (
        ("pre-cutoff-control", date.fromordinal(end.toordinal() - 1)),
        ("exclusive-cutoff", end),
        ("post-cutoff", date.fromordinal(end.toordinal() + 1)),
    ):
        expected_allowed = day < end
        try:
            request = config.plan(today=day)
        except fireworks_free.FreeTierError as exc:
            row = {
                "label": label,
                "date": str(day),
                "allowed": False,
                "blocked_before_network": True,
                "error": str(exc),
            }
        else:
            service = _DryRunService()
            _trainer, calls = fireworks_free.issue_plan_invocation(request, service)
            row = {
                "label": label,
                "date": str(day),
                "allowed": True,
                "request": request,
                "invoked": {
                    "create_lora_training_client": service.create_kwargs,
                    "training_calls": calls,
                },
            }
        scenarios.append(row)
        evidence.check(
            row["allowed"] is expected_allowed,
            f"Fireworks free-training request on {day} is {'allowed' if expected_allowed else 'blocked'}",
        )
        if row["allowed"]:
            kwargs = row["request"]["kwargs"]
            evidence.check(
                row["request"]["api_client"] == "fireworks.training.sdk.FiretitanServiceClient"
                and row["request"]["method"] == "create_lora_training_client"
                and kwargs == {
                    "base_model": FREE_TEACHER, "rank": config.lora_rank,
                    "alpha": config.lora_alpha, "training_tier": "free",
                },
                "Fireworks API client invocation uses create_lora_training_client with the exact free-tier kwargs",
            )
            evidence.check(
                row["invoked"]["create_lora_training_client"] == kwargs
                and row["invoked"]["training_calls"] == ["forward_backward", "optim_step"],
                "Fireworks dry run invoked the client factory offline and bound both training calls",
            )
        else:
            evidence.check(
                "promo expired" in row["error"] or "ineligible" in row["error"],
                f"Fireworks request on {day} fails closed before any network call",
            )
    return scenarios


def route_assertions(today: date, evidence: Evidence) -> list[dict]:
    end = fireworks_free.FIREWORKS_FREE_PROMO_END
    rows = []
    for label, day in (
        ("current-date", today),
        ("pre-cutoff-control", date.fromordinal(end.toordinal() - 1)),
        ("exclusive-cutoff", end),
        ("post-cutoff", date.fromordinal(end.toordinal() + 1)),
    ):
        route = rsi.route(FREE_TEACHER, today=day)
        backends = route["backends"]
        row = {"label": label, "date": str(day), "backends": backends}
        rows.append(row)
        if day < end:
            evidence.check(
                backends[:2] == ["fireworks-free", "colab-g4"],
                f"router on {day} orders Fireworks free training before the Colab G4 fallback",
            )
        else:
            evidence.check(
                "fireworks-free" not in backends and backends[0] == "colab-g4",
                f"router on {day} removes Fireworks free training and falls back to Colab G4",
            )
    return rows


def run_promote_dryrun(day: date, *extra: str) -> dict:
    argv = [
        "--from-repo",
        "dryrun/candidate=model.gguf",
        "--dryrun",
        *extra,
    ]
    stdout, stderr = io.StringIO(), io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        rc = promote_flagship.main(argv, today=day)
    return {"date": str(day), "argv": argv, "returncode": rc, "stdout": stdout.getvalue(), "stderr": stderr.getvalue()}


def release_gate_assertions(evidence: Evidence) -> list[dict]:
    end = fireworks_free.FIREWORKS_FREE_PROMO_END
    before = date.fromordinal(end.toordinal() - 1)
    rows = [
        {"label": "pre-cutoff-no-fallback", **run_promote_dryrun(before)},
        {"label": "cutoff-no-fallback", **run_promote_dryrun(end)},
        {"label": "cutoff-zero-fallback", **run_promote_dryrun(end, "--paid-fallback-usd", "0")},
        {"label": "cutoff-nonzero-fallback", **run_promote_dryrun(end, "--paid-fallback-usd", "0.01")},
    ]
    by_label = {row["label"]: row for row in rows}
    evidence.check(by_label["pre-cutoff-no-fallback"]["returncode"] == 0, "pre-cutoff release dry run remains allowed")
    evidence.check(
        by_label["cutoff-no-fallback"]["returncode"] == 2
        and "the release needs a $0 paid fallback" in by_label["cutoff-no-fallback"]["stderr"],
        "release dry run at the cutoff is refused without a paid-fallback declaration",
    )
    evidence.check(
        by_label["cutoff-zero-fallback"]["returncode"] == 0
        and "paid fallback declared at $0" in by_label["cutoff-zero-fallback"]["stdout"],
        "release dry run at the cutoff follows the declared exact-$0 paid fallback path",
    )
    evidence.check(
        by_label["cutoff-nonzero-fallback"]["returncode"] == 2,
        "release dry run at the cutoff refuses a non-zero paid fallback",
    )
    return rows


def build_receipt(artifact_dir: Path) -> tuple[dict, list[str]]:
    evidence = Evidence()
    now = datetime.now(UTC)
    today = now.date()
    evidence.log(f"starting G43 trigger dry run for UTC date {today}; no network, GPU, or cloud dispatch")
    with tempfile.TemporaryDirectory(prefix="g43-colab-pipeline-") as tmp:
        colab = invoke_colab_g4(Path(tmp), evidence)
    fireworks_rows = fireworks_request_scenarios(evidence)
    route_rows = route_assertions(today, evidence)
    release_rows = release_gate_assertions(evidence)

    cutoff = str(fireworks_free.FIREWORKS_FREE_PROMO_END)
    fireworks_at_cutoff = next(row for row in fireworks_rows if row["date"] == cutoff)
    zero_fallback = next(row for row in release_rows if row["label"] == "cutoff-zero-fallback")
    evidence.check(
        not fireworks_at_cutoff["allowed"] and zero_fallback["returncode"] == 0,
        f"on or after {cutoff}, Fireworks free requests are blocked and the exact-$0 fallback path is confirmed",
    )

    status = "pass" if not evidence.failures else "fail"
    receipt = {
        "schema": SCHEMA,
        "status": status,
        "generated_at_utc": now.isoformat().replace("+00:00", "Z"),
        "current_date_utc": str(today),
        "fireworks_free_promo_end": cutoff,
        "cutoff_rule": "exclusive UTC cutoff: free Fireworks training is unavailable on or after this date",
        "network": False,
        "gpu": False,
        "cloud_dispatch": False,
        "invocations": {
            "colab_g4_notebook": colab,
            "fireworks_api_client": fireworks_rows,
        },
        "route_assertions": route_rows,
        "release_gate_assertions": release_rows,
        "failures": evidence.failures,
        "log": evidence.lines,
    }
    artifact_dir.mkdir(parents=True, exist_ok=True)
    evidence.log(f"writing {artifact_dir / 'g43-training-trigger-dryrun.json'}")
    evidence.log(f"writing {artifact_dir / 'g43-training-trigger-dryrun.log'}")
    receipt["log"] = evidence.lines
    (artifact_dir / "g43-training-trigger-dryrun.json").write_text(json.dumps(receipt, indent=2) + "\n")
    (artifact_dir / "g43-training-trigger-dryrun.log").write_text("\n".join(evidence.lines) + "\n")
    return receipt, evidence.lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path("data/run/g43-training-trigger"),
        help="directory for the JSON receipt and text log",
    )
    args = parser.parse_args(argv)
    receipt, _lines = build_receipt(args.artifact_dir)
    return 0 if receipt["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
