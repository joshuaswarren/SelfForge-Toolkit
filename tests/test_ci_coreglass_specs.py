"""The Coreglass spec gate (tools/ci_coreglass_specs.py): the ways it must refuse to pass.

Hermetic: these cover the bundle, pin and tracked-kernel checks. The real runner judges the real
bundle, and rejects the planted violations, in .github/workflows/coreglass-specs.yml.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import ci_coreglass_specs as gate

APPLE_ROWS = [{"invariant": name} for name in
              ("NUM-ULP-ACCURACY", "GPU-SMEM-BUDGET", "GPU-SPILL-APPLE", "GPU-OCC-APPLE")]


def write_pack(specs, pack, schema=gate.PACK_SCHEMA):
    doc = {"schema": schema, "pack": pack, "invariants": [{"id": f"{pack}-1"}]}
    (specs / f"{pack}.json").write_text(json.dumps(doc))


def repo_with(tmp_path, files):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for name, content in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
    return tmp_path


def evidence(source, rows=APPLE_ROWS):
    digest = hashlib.sha256(source.encode()).hexdigest()
    return json.dumps({"schema": gate.EVIDENCE_SCHEMA, "source_sha256": digest, "observations": rows})


def test_full_bundle_is_read(tmp_path):
    for pack in gate.ROLES:
        write_pack(tmp_path, pack)
    assert set(gate.bundle(tmp_path)) == set(gate.ROLES)


@pytest.mark.parametrize("removed", sorted(gate.ROLES))
def test_missing_pack_fails(tmp_path, removed):
    for pack in gate.ROLES.keys() - {removed}:
        write_pack(tmp_path, pack)
    with pytest.raises(gate.GateError, match=f"no {removed} pack"):
        gate.bundle(tmp_path)


def test_pack_of_another_schema_fails(tmp_path):
    write_pack(tmp_path, "numerics", schema="coreglass/spec-pack/v0")
    with pytest.raises(gate.GateError, match="not a coreglass/spec-pack/v1 file"):
        gate.bundle(tmp_path)


def test_checkout_not_at_the_pin_fails(tmp_path):
    repo_with(tmp_path, {})
    with pytest.raises(gate.GateError, match="not at the pinned"):
        gate.commit_of(tmp_path, "0" * 40)


def test_kernel_without_evidence_fails(tmp_path):
    repo = repo_with(tmp_path, {"kernels/add.metal": "kernel"})
    with pytest.raises(gate.GateError, match="unverified kernel kernels/add.metal"):
        gate.kernel_observations(repo)


def test_kernel_with_current_evidence_is_judged(tmp_path):
    repo = repo_with(tmp_path, {"add.metal": "kernel", "add.metal.coreglass.json": evidence("kernel")})
    assert gate.kernel_observations(repo) == APPLE_ROWS


def test_kernel_with_stale_evidence_fails(tmp_path):
    repo = repo_with(tmp_path, {"add.metal": "edited", "add.metal.coreglass.json": evidence("kernel")})
    with pytest.raises(gate.GateError, match="stale source_sha256"):
        gate.kernel_observations(repo)


def test_only_grader_fixtures_are_exempt(tmp_path):
    repo = repo_with(tmp_path, {"tests/fixtures/task/bug.metal": "kernel"})
    assert gate.kernel_observations(repo) == []
    repo_with(repo, {"tests/bench/bug.metal": "kernel"})
    with pytest.raises(gate.GateError, match="unverified kernel tests/bench/bug.metal"):
        gate.kernel_observations(repo)
