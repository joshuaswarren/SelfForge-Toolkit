#!/usr/bin/env python3
"""The Coreglass spec v1 bundle, checked in CI by the Coreglass spec runner.

`coreglass check-specs` reads the spec pack in `specs/` of a coreglass checkout and checks it by
machine, with no GPU: kernel numerics (`numerics.json`), GPU register ceilings (`gpu-registers.json`)
and Neural Engine anti-hang bounds (`ane-safety.json`). It exits 1 on a violation. This wrapper runs
that runner on a pinned checkout, so a spec the runner rejects fails SelfForge-Toolkit CI as well, and
it refuses the ways such a gate could pass without having checked anything:

* the checkout is not the pinned commit, so another bundle was judged;
* the `coreglass` that ran is not the one in the checkout;
* the bundle is not of schema `coreglass/spec-pack/v1`, or lacks kernel numerics, GPU registers,
  ANE safety or ANE hardware;
* the runner passes a planted violation: a rounding vector that is not nearest-even, a bound the
  code contradicts, an output 2 ULP from its reference, a spilled kernel register, an occupancy
  regression, a shared-memory ceiling breach, a watchdog range no value is within, a timeout the
  driver refuses, a watchdog petted less than twice per timeout, a metric that was never measured,
  a recovery logged before the timeout it recovers from.

Each tracked GPU or ANE kernel needs a sibling <source>.coreglass.json: a coreglass/spec-evidence/v1
document with source_sha256 over the source bytes and observations for accuracy plus GPU shared
memory, spills and occupancy or ANE timeout and headroom. The runner judges every observation.
Kernels under tests/fixtures/ are exempt: they are grader inputs with planted bugs, never shipped.

Ported from joshuaswarren/omarchy-studio tools/ci_coreglass_specs.py; the fixtures exemption is the
only difference in what it judges.

    python3 tools/ci_coreglass_specs.py --coreglass DIR [--repo DIR] [--pin SHA] [--report FILE]

Exit 0 when the bundle holds and every planted violation is rejected, 1 otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPOSITORY = "joshuaswarren/coreglass"
PACK_SCHEMA = "coreglass/spec-pack/v1"
EVIDENCE_SCHEMA = "coreglass/spec-evidence/v1"
REPORT_SCHEMA = "coreglass/spec-check/v1"
RUNNER = Path("coreglass") / "spec_check.py"

# Required v1 packs. Any additional pack is still checked under its own name.
ROLES = {"numerics": "kernel numerics", "ane-safety": "anti-hang",
         "gpu-registers": "GPU register ceilings", "ane-hardware": "ANE hardware"}


class GateError(Exception):
    """The gate cannot vouch for what it was about to check."""


# A planted violation goes into a copy of one spec file (edit) or into a file of evidence
# (observation). The runner must report it as `kind`, under `invariant`.

def _not_nearest_even(row):
    row["vectors"][0]["bits"] = "0x3c01"  # 0x1.002p+0 is stored as 0x3c00 in fp16


def _looser_kl_ceiling(row):
    row["metrics"]["kl_nats"]["max"] = 0.02  # coreglass.gate enforces 0.01


def _empty_watchdog_range(row):
    row["metrics"]["wdt_timeout_sec"]["max"] = 4  # min stays 5


class Control:
    def __init__(self, pack, planted, kind, invariant, edit=None, observation=None):
        self.pack, self.planted, self.kind, self.invariant = pack, planted, kind, invariant
        self.edit, self.observation = edit, observation

    def install(self, specs, folder):
        """(specs folder, evidence file) for the runner: an edited copy of `specs`, or `specs` and
        the planted evidence."""
        if self.edit is None:
            evidence = folder / "evidence.json"
            doc = {"schema": EVIDENCE_SCHEMA, "observations": [{"invariant": self.invariant, **self.observation}]}
            evidence.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
            return specs, evidence
        copied = folder / "specs"
        shutil.copytree(specs, copied)
        path = copied / f"{self.pack}.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        row = next((r for r in doc["invariants"] if r.get("id") == self.invariant), None)
        if row is None:
            raise GateError(f"{self.pack}.json has no {self.invariant}: rewrite this control for the new pin")
        self.edit(row)
        path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        return copied, None


PLANTED = (
    Control("numerics", "an fp16 rounding vector that is not the nearest number, ties to even",
            "pack", "RND-F16-NEAREST-EVEN", edit=_not_nearest_even),
    Control("numerics", "a KL ceiling of 0.02 nats, which the code that enforces it does not have",
            "drift", "NUM-KL-TOP-K", edit=_looser_kl_ceiling),
    Control("numerics", "an output 2 ULP from its reference in fp16", "evidence", "NUM-ULP-ACCURACY",
            observation={"dtype": "f16", "candidate": [1.0], "reference": [1.001953125]}),
    Control("gpu-registers", "a kernel with one spilled AMD vector register",
            "evidence", "GPU-SPILL-AMD",
            observation={"values": {"spilled_vgprs": 1, "spilled_sgprs": 0, "scratch_bytes": 0}}),
    Control("gpu-registers", "a kernel whose 48 registers do not leave every sm_120 warp resident",
            "evidence", "GPU-OCC-NVIDIA", observation={"class": "sm_120", "registers": 48}),
    Control("gpu-registers", "a kernel one byte over the 48 KiB shared-memory ceiling",
            "evidence", "GPU-SMEM-BUDGET", observation={"values": {"smem_bytes": 49153}}),
    Control("ane-safety", "a watchdog range of 5 to 4 seconds, which no value is within",
            "pack", "ANE-WDT-TIMEOUT-RANGE", edit=_empty_watchdog_range),
    Control("ane-safety", "a task-manager timeout of 50 ms, under the 100 ms the driver refuses",
            "evidence", "ANE-TM-TIMEOUT-RANGE", observation={"values": {"tm_timeout_ms": 50}}),
    Control("ane-safety", "a watchdog petted every 16 s against a 30 s timeout: less than twice",
            "evidence", "ANE-WDT-PET-INTERVAL",
            observation={"values": {"ping_interval_sec": 16, "wdt_timeout_sec": 30}}),
    Control("ane-safety", "an abort latency with nothing measured, which must not read as 0",
            "evidence", "ANE-TM-ABORT-LATENCY", observation={"values": {}}),
    Control("ane-safety", "a recovery logged before the timeout it recovers from",
            "evidence", "ANE-TM-RECOVERY",
            observation={"lines": ["ane: tm recovered: idle", "ane: tm completion failed: -110"]}),
)


def run_runner(python, checkout, specs, evidence=None):
    """The runner's exit code, its report (None when it printed none) and its stderr."""
    command = [python, "-m", "coreglass", "check-specs", "--specs", str(specs), "--json"]
    if evidence is not None:
        command.insert(4, str(evidence))
    run = subprocess.run(command, cwd=checkout, capture_output=True, text=True)
    try:
        report = json.loads(run.stdout)
    except ValueError:
        report = None
    return run.returncode, report, run.stderr.strip()


def read_pack(path):
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise GateError(f"{path.name} is not JSON: {exc}") from exc
    rows = doc.get("invariants") if isinstance(doc, dict) else None
    if (not isinstance(rows, list) or not rows or doc.get("schema") != PACK_SCHEMA
            or not isinstance(doc.get("pack"), str)):
        raise GateError(f"{path.name} is not a {PACK_SCHEMA} file: this is not the spec v1 bundle")
    return doc["pack"], [row.get("id", "?") if isinstance(row, dict) else "?" for row in rows]


def bundle(specs):
    """pack -> (file, invariant ids) of the spec files, refusing one that is not of the v1 schema."""
    files = sorted(specs.glob("*.json"))
    if not files:
        raise GateError(f"{specs}: no spec files")
    table = {}
    for path in files:
        pack, ids = read_pack(path)
        if pack in table:
            raise GateError(f"{path.name} claims the pack {pack} that {table[pack][0]} also claims")
        table[pack] = (path.name, ids)
    missing = sorted(ROLES.keys() - table.keys())
    if missing:
        raise GateError(f"the bundle has no {', '.join(missing)} pack")
    return table


def commit_of(checkout, pin):
    """The commit the checkout is at, which must be the pin when one is given."""
    head = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], capture_output=True, text=True)
    commit = head.stdout.strip() if head.returncode == 0 else None
    if pin and commit != pin:
        raise GateError(f"{checkout.name} is at {commit or 'no commit'}, not at the pinned {pin}")
    return commit


def runner_file(python, checkout):
    """The package the runner is imported from, which must be the checkout's own."""
    probe = subprocess.run([python, "-c", "import coreglass; print(coreglass.__file__ or '')"],
                           cwd=checkout, capture_output=True, text=True)
    if probe.returncode != 0 or not probe.stdout.strip():
        why = (probe.stderr or probe.stdout).strip().splitlines()[-1:] or ["it does not import"]
        raise GateError(f"{checkout} has no coreglass to run: {why[0]}")
    origin = Path(probe.stdout.strip()).resolve()
    if not origin.is_relative_to(checkout.resolve()):
        raise GateError(f"the coreglass that would run is {origin}, not the one in {checkout}")
    return origin


def valid_report_shape(report):
    if not isinstance(report, dict):
        return False
    counted = report.get("invariants")
    return (report.get("schema") == REPORT_SCHEMA and isinstance(report.get("ok"), bool)
            and type(counted) is int and counted >= 0 and isinstance(report.get("packs"), list)
            and isinstance(report.get("violations"), list))


def read_report(report):
    """The report as this gate reads it, or a GateError when the runner printed something else."""
    if not valid_report_shape(report):
        raise GateError(f"the runner printed no {REPORT_SCHEMA} report")
    if not all(isinstance(row, dict) for row in report["violations"] + report["packs"]):
        raise GateError("the report lists a violation or a pack that is not an object")
    if report["ok"] != (not report["violations"]):
        raise GateError("the report's ok does not follow from its violations")
    return report


def rejected(control, code, report, err):
    """The violation the runner reported for a planted one, or a GateError when it did not.

    Only exit 1 on a readable report that is not ok, and that names this violation of this kind,
    counts: an exit 0 with a violation listed, a report about something else, a failure for another
    reason, and a usage error are not the runner rejecting what was planted."""
    if code != 1:
        why = f"it exited {code}{': ' + err[:300] if err else ''}"
    else:
        try:
            report = read_report(report)
        except GateError as exc:
            why = f"it exited 1 and {exc}"
        else:
            found = [v for v in report["violations"]
                     if v.get("kind") == control.kind and v.get("invariant") == control.invariant]
            if found:
                return found[0]
            why = (f"it failed for another reason: {json.dumps(report['violations'])[:300]}"
                   if not report["ok"] else "it exited 1 on a report that says ok")
    raise GateError(f"the runner did not reject a planted violation, so the gate is vacuous: "
                    f"{control.pack}: {control.planted} ({control.invariant}); {why}")


def about(report, table):
    """Whether the report is about the bundle that was read: the same packs by file and, when it
    says ok, as many valid invariants as the pack holds rows."""
    named = {p.get("pack"): p.get("file") for p in report["packs"]}
    read = {pack: file for pack, (file, _) in table.items()}
    if len(report["packs"]) != len(table) or named != read:
        def listed(packs):
            return ", ".join(f"{pack} ({file})" for pack, file in sorted(packs.items(), key=str)) or "no pack"

        raise GateError(f"the report is not about the bundle that was read: it names {listed(named)}; "
                        f"the bundle is {listed(read)}")
    rows = sum(len(ids) for _, ids in table.values())
    if report["ok"] and report["invariants"] != rows:
        raise GateError(f"the report says ok with {report['invariants']} valid invariants; the bundle has {rows} rows")


# Portable compute shaders can be measured on any GPU family covered by the pack.
KERNEL_TARGETS = {
    ".cu": "NVIDIA", ".cuh": "NVIDIA", ".ptx": "NVIDIA", ".cubin": "NVIDIA",
    ".metal": "APPLE", ".metallib": "APPLE", ".hip": "AMD", ".hsaco": "AMD",
    ".cl": None, ".comp": None, ".wgsl": None, ".spv": None, ".glsl": None, ".hlsl": None, ".sycl": None,
    ".mil": "ANE", ".ane": "ANE", ".hwx": "ANE", ".anec": "ANE", ".anep": "ANE",
}
SIDECAR = ".coreglass.json"
# Harbor task fixtures: sources with planted bugs that the sandboxed grader repairs.
FIXTURES = "tests/fixtures/"


def require_coverage(receipt, rows, target):
    if not isinstance(rows, list) or not all(isinstance(r, dict) and isinstance(r.get("invariant"), str) for r in rows):
        raise GateError(f"{receipt}: invalid observations")
    ids = {r["invariant"] for r in rows}
    if target == "ANE":
        missing = {"NUM-ULP-ACCURACY", "ANE-TM-TIMEOUT-RANGE", "ANE-TM-HEADROOM"} - ids
        if missing:
            raise GateError(f"{receipt}: missing ANE measurements: {', '.join(sorted(missing))}")
        return
    require_gpu_coverage(receipt, ids, target)


def require_gpu_coverage(receipt, ids, target):
    targets = [target] if target else ["NVIDIA", "AMD", "APPLE"]
    for gpu in targets:
        required = {"NUM-ULP-ACCURACY", "GPU-SMEM-BUDGET", f"GPU-SPILL-{gpu}", f"GPU-OCC-{gpu}"}
        if required <= ids:
            return
    raise GateError(f"{receipt}: need NUM-ULP-ACCURACY, GPU-SMEM-BUDGET, GPU-SPILL-{target or '*'} "
                    f"and GPU-OCC-{target or '*'} for the same target")


def kernel_rows(source, receipt, target):
    if source.is_symlink() or receipt.is_symlink():
        raise GateError(f"{source}: kernel and evidence must be regular files")
    try:
        doc = json.loads(receipt.read_text(encoding="utf-8"))
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
    except (OSError, ValueError) as exc:
        raise GateError(f"{receipt}: cannot verify {source}: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("schema") != EVIDENCE_SCHEMA:
        raise GateError(f"{receipt}: expected {EVIDENCE_SCHEMA}")
    if doc.get("source_sha256") != digest:
        raise GateError(f"{receipt}: missing or stale source_sha256 for {source}")
    rows = doc.get("observations")
    require_coverage(receipt, rows, target)
    return rows


def kernel_observations(repo):
    files = subprocess.run(["git", "ls-files", "-z"], cwd=repo, capture_output=True)
    if files.returncode:
        raise GateError(f"cannot enumerate tracked kernels: {files.stderr.decode(errors='replace').strip()}")
    tracked = set(files.stdout.decode(errors="surrogateescape").split("\0"))
    rows = []
    for name in sorted(tracked):
        if name.endswith(SIDECAR) and name.removesuffix(SIDECAR) not in tracked:
            raise GateError(f"stale evidence {name}: no tracked kernel")
        suffix = Path(name).suffix.lower()
        if suffix not in KERNEL_TARGETS or name.startswith(FIXTURES):
            continue
        receipt = name + SIDECAR
        if receipt not in tracked:
            raise GateError(f"unverified kernel {name}: missing tracked {receipt}")
        rows.extend(kernel_rows(repo / name, repo / receipt, KERNEL_TARGETS[suffix]))
    return rows


def gate(checkout, pin=None, report_file=None, python=sys.executable, out=sys.stdout, repo=Path(".")):
    """Run the spec runner on `checkout`; print what it checked; 0 when the bundle holds and every
    planted violation is rejected. Anything else is a GateError."""
    def say(text=""):
        print(text, file=out, flush=True)

    checkout = Path(checkout)
    specs, runner = checkout / "specs", checkout / RUNNER
    if not runner.is_file():
        raise GateError(f"{checkout} has no {RUNNER}: this commit predates the spec runner")
    commit = commit_of(checkout, pin)
    origin = runner_file(python, checkout)
    table = bundle(specs)
    version = subprocess.run([python, "--version"], capture_output=True, text=True).stdout.strip()
    say(f"coreglass spec gate: {REPOSITORY} at {commit or 'an unversioned tree'}"
        f"{', the pinned commit' if pin else ''}, {version}, "
        f"runner {origin.parent.relative_to(checkout.resolve())} (python -m coreglass check-specs)")

    held = check_kernels(python, checkout, specs, table, repo, say)
    if report_file:
        Path(report_file).write_text(json.dumps(held, indent=2) + "\n", encoding="utf-8")
    check_controls(python, checkout, specs, table, say)
    say(f"coreglass spec gate: PASS ({held['invariants']} invariants hold at {(commit or '?')[:12]}; "
        f"{len(PLANTED)} planted violations rejected)")
    return 0


def check_kernels(python, checkout, specs, table, repo, say):
    rows = kernel_observations(repo)
    say(f"  tracked kernel observations: {len(rows)}")
    with tempfile.TemporaryDirectory(prefix="tracked-kernels-") as tmp:
        evidence = None
        if rows:
            evidence = Path(tmp) / "evidence.json"
            evidence.write_text(json.dumps({"schema": EVIDENCE_SCHEMA, "observations": rows}), encoding="utf-8")
        code, held, err = run_runner(python, checkout, specs, evidence)
    if code != 0 and held is None:
        raise GateError(f"check-specs did not run (exit {code}): {err[-600:]}")
    held = read_report(held)
    print_report(held, table, say)
    if code != 0 or not held["ok"]:
        raise GateError(f"check-specs rejected the bundle (exit {code}): {len(held['violations'])} "
                        f"violation{'s' if len(held['violations']) != 1 else ''}")
    about(held, table)
    expected = [{"observation": i, "invariant": row["invariant"], "ok": True} for i, row in enumerate(rows)]
    if held.get("observations") != expected:
        raise GateError("the runner did not verify every tracked kernel observation")
    return held


def print_report(held, table, say):
    say(f"coreglass spec runner: check-specs on {len(table)} spec files of {PACK_SCHEMA}; "
        f"report {held['schema']}")
    counts = {p.get("pack"): p.get("invariants") for p in held["packs"]}
    for pack in [*ROLES, *sorted(table.keys() - ROLES.keys())]:
        file, ids = table[pack]
        bad = [v for v in held["violations"] if str(v.get("where", "")).startswith(file + ":")]
        say(f"  {ROLES.get(pack, 'pack'):<22}{file:<22}{counts.get(pack) or 0:>2} invariants  "
            f"{'ok' if not bad else str(len(bad)) + ' VIOLATED'}")
        say(f"    {' '.join(ids)}")
    for v in held["violations"]:
        say(f"    [{v.get('kind')}] {v.get('invariant')} ({v.get('where')}): {v.get('detail')}")


def check_controls(python, checkout, specs, table, say):
    say(f"  planted violations, each of which must fail the pipeline: {len(PLANTED)}")
    with tempfile.TemporaryDirectory(prefix="coreglass-spec-gate-") as tmp:
        for control in PLANTED:
            folder = Path(tmp) / control.invariant.lower()
            folder.mkdir()
            try:
                planted_specs, evidence = control.install(specs, folder)
            except GateError as exc:
                raise GateError(f"cannot plant a violation: {exc}") from exc
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise GateError(f"cannot plant {control.invariant}: {exc!r}; rewrite this control for the "
                                f"new pin") from exc
            code, report, err = run_runner(python, checkout, planted_specs, evidence)
            found = rejected(control, code, report, err)
            about(report, table)
            say(f"    rejected  {ROLES.get(control.pack, control.pack):<22}{control.kind:<9}{control.invariant}")
            say(f"      planted: {control.planted}")
            say(f"      runner:  [{found.get('kind')}] ({found.get('where')}): {found.get('detail')}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coreglass", type=Path, required=True,
                        help=f"a checkout of {REPOSITORY}: its specs/ folder and its runner")
    parser.add_argument("--repo", type=Path, default=Path("."), help="git checkout whose kernels are judged (default: cwd)")
    parser.add_argument("--pin", metavar="SHA",
                        help="the commit the checkout must be at; CI passes the workflow's pin")
    parser.add_argument("--report", type=Path, metavar="FILE",
                        help="also write the runner's report of the bundle to this file")
    args = parser.parse_args(argv)
    try:
        return gate(args.coreglass, args.pin, args.report, repo=args.repo)
    except GateError as exc:
        print(f"coreglass spec gate: FAIL: {exc}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
