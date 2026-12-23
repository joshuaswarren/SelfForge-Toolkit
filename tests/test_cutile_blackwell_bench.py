import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cutile_blackwell_bench as cbb  # noqa: E402


def test_plan_matches_blackwell_reference_kernel_contract():
    plan = cbb.build_plan()

    assert plan["schema"] == "cutile-blackwell-bench/1"
    assert plan["source"] == {
        "repo": "NVIDIA/cuda-rust",
        "component": "cutile-rs",
        "license": "Apache-2.0",
    }
    assert plan["weight_free"] is True
    assert [t["arch"] for t in plan["targets"]] == ["sm_120", "sm_121"]
    assert plan["receipts"] == ["cuda-xray-tile-ir/1", "cuda-xray-safe-kernel/1"]

    kernel = plan["kernels"][0]
    assert kernel["name"] == "safe_gemm_sol"
    assert kernel["tile_shape"] == {"m": 128, "n": 128, "k": 64}
    assert kernel["parity_reference"] == "cublasLt"
    assert kernel["gates"]["zero_spill"] is True
    assert kernel["gates"]["cublaslt_parity"] == {"abs_tol": 0.01, "rel_tol": 0.01}


def test_plan_is_deterministic_and_arch_filter_is_checked():
    assert cbb.build_plan() == cbb.build_plan()
    assert [t["arch"] for t in cbb.build_plan(("sm_121",))["targets"]] == ["sm_121"]
    with pytest.raises(ValueError, match="unsupported arch"):
        cbb.build_plan(("sm_100",))


def test_cli_emits_machine_readable_stub_without_a_gpu():
    script = Path(__file__).resolve().parents[1] / "scripts" / "cutile_blackwell_bench.py"
    out = subprocess.run(
        [sys.executable, str(script), "--emit-plan"],
        check=True,
        capture_output=True,
        text=True,
    )
    plan = json.loads(out.stdout)
    assert plan["status"] == "stub"
    assert plan["runner"]["implemented"] is False
    cbb.validate_plan(plan)
