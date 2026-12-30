"""CPU-only checks for the hardware FP8 plan, scale schedule and loss guard."""

import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import fp8_training_recipe as fp8


@pytest.mark.parametrize(
    "target,kernel,size,scale_format",
    [("m6", "Metal 4.1 NAX matmul2d", 128, "fp32"), ("blackwell", "MXFP8 Tensor Cores", 32, "ue8m0")],
)
def test_hardware_plan(target, kernel, size, scale_format):
    plan = fp8.FP8TrainingConfig(target).plan()
    assert plan["target"] == target
    assert (plan["steps"], plan["eval_every"], plan["seed"]) == (400, 50, 42)
    assert plan["batch_size"] * plan["gradient_accumulation"] * plan["sequence_length"] == 8192
    assert plan["fp16"]["linear_gemm"] == "fp16"
    assert {"master_weights", "optimizer_state", "accumulation", "loss"} <= set(plan["fp32"])
    candidate = plan["fp8"]
    assert kernel in candidate["requires"]
    assert candidate["linear_gemm"] == "e4m3fn"
    assert candidate["scaling"] == "dynamic_per_k_block"
    assert (candidate["block_size"], candidate["scale_format"]) == (size, scale_format)
    assert candidate["amax_history"] == 1
    assert plan["max_validation_loss_increase"] == 0.03


@pytest.mark.parametrize(
    "change",
    [
        dict(target="m5"),
        dict(target="hopper"),
        dict(steps=0),
        dict(eval_every=-1),
        dict(seed=-1),
        dict(seed=False),
        dict(amax_history=0),
        dict(amax_history=1.5),
    ],
)
def test_bad_config(change):
    with pytest.raises(ValueError):
        fp8.FP8TrainingConfig(**({"target": "m6"} | change))


def test_metal_independent_k_blocks_signed_peak_zero_and_partial_tail():
    scaler = fp8.DynamicBlockScaler(fp8.FP8TrainingConfig("m6"))
    row = [1.0] * 127 + [-672.0] + [0.0] * 128 + [3.5]
    assert scaler.scales_for_row(row) == (1.5, 1.0, 3.5 / 448)
    # Default is current scaling, not delayed scaling or a permanent high-water mark.
    assert scaler.update([112, 896, 0]) == (0.25, 2.0, 1.0)


def test_blackwell_uses_smallest_covering_ue8m0_scale():
    scaler = fp8.DynamicBlockScaler(fp8.FP8TrainingConfig("blackwell"))
    row = [0] * 31 + [-224] + [224.01] * 32 + [449]
    assert scaler.scales_for_row(row) == (0.5, 1.0, 2.0)
    assert scaler.update([0, 1e-44, 448]) == (1.0, 2.0**-127, 1.0)


@pytest.mark.parametrize("target", fp8.TARGETS)
def test_scales_cover_finite_range_without_overflow(target):
    peaks = [1e-44, 1e-12, 0.125, 7.25, 1e12, fp8.FP32_MAX]
    scales = fp8.DynamicBlockScaler(fp8.FP8TrainingConfig(target)).update(peaks)
    for peak, scale in zip(peaks, scales, strict=True):
        assert 0 < scale < math.inf
        assert peak / scale <= 448
        if target == "blackwell":
            assert math.frexp(scale)[0] == 0.5
        else:
            assert struct.unpack("f", struct.pack("f", scale))[0] == scale


def test_rolling_max_includes_current_block_expires_spikes_and_rejects_bad_updates_atomically():
    scaler = fp8.DynamicBlockScaler(fp8.FP8TrainingConfig("m6", amax_history=2))
    assert scaler.update([896, 112]) == (2.0, 0.25)
    for bad in ([], [0], [-1, 2], [3, math.inf], [True, 0], [1e40, 0]):
        with pytest.raises(ValueError):
            scaler.update(bad)
    with pytest.raises(ValueError, match="operand"):
        scaler.scales_for_row([10, math.nan] + [0] * 127)
    assert scaler.update([224, 448]) == (2.0, 1.0)
    assert scaler.update([112, 224]) == (0.5, 1.0)


def receipt(precision, *losses):
    return {
        "precision": precision,
        "target": "m6",
        "seed": 42,
        "checkpoint": "initial-weights",
        "train_data": "batches-v1",
        "validation_data": "held-out-v1",
        "validation": [{"step": i * 50, "valLoss": loss} for i, loss in enumerate(losses, 1)],
    }


def test_wholechip_400_step_validation_curve():
    # RavenscarAI/WholeChip@e47bdc8: valLoss in wc-curve-stories110m-{fp16,fp8}-400.jsonl
    baseline = receipt(
        "fp16", 5.6657877, 4.322708, 3.8748636, 3.6351106, 3.4655502, 3.3558643, 3.2745802, 3.210455
    )
    candidate = receipt(
        "fp8", 5.566053, 4.2750435, 3.8626246, 3.6386833, 3.479866, 3.3699474, 3.2957335, 3.2387648
    )
    result = fp8.validation_gate(fp8.FP8TrainingConfig("m6"), baseline, candidate)
    assert result["passed"] is True
    assert result["max_drift"] == 0.0283098
    assert result["worst_step"] == 400
    assert result["pairs"][0] == {"step": 50, "fp16": 5.6657877, "fp8": 5.566053, "drift": -0.0997347}


@pytest.mark.parametrize("loss,passed", [(0.5, True), (1.03, True), (math.nextafter(1.03, math.inf), False)])
def test_tolerance_is_inclusive_and_one_sided(loss, passed):
    cfg = fp8.FP8TrainingConfig("m6", steps=50)
    result = fp8.validation_gate(cfg, receipt("fp16", 1), receipt("fp8", loss))
    assert result["passed"] is passed
    assert result["tolerance"] == 0.03


def test_later_recovery_cannot_mask_a_breach_and_final_short_interval_is_checked():
    cfg = fp8.FP8TrainingConfig("m6", steps=115)
    baseline = receipt("fp16", 3, 2, 1)
    candidate = receipt("fp8", 2, 2.031, 0.8)
    for run in (baseline, candidate):
        run["validation"][-1]["step"] = 115
    result = fp8.validation_gate(cfg, baseline, candidate)
    assert result["passed"] is False
    assert result["worst_step"] == 100
    assert result["max_drift"] == 0.031
    assert result["pairs"][-1]["step"] == 115


@pytest.mark.parametrize(
    "key,bad",
    [
        ("precision", "fp16"),
        ("target", "blackwell"),
        ("seed", 43),
        ("seed", 42.0),
        ("checkpoint", "different"),
        ("train_data", "shuffled"),
        ("validation_data", None),
    ],
)
def test_refuse_unpaired_experiments(key, bad):
    cfg = fp8.FP8TrainingConfig("m6", steps=50)
    with pytest.raises(ValueError):
        fp8.validation_gate(cfg, receipt("fp16", 1), receipt("fp8", 1) | {key: bad})


@pytest.mark.parametrize("steps", [[], [50], [50, 50], [100, 50], [50, 99], [50.0, 100], [50, 100, 150]])
def test_even_two_identically_incomplete_or_misaligned_curves_are_refused(steps):
    cfg = fp8.FP8TrainingConfig("m6", steps=100)
    baseline = receipt("fp16")
    baseline["validation"] = [{"step": step, "valLoss": 1} for step in steps]
    with pytest.raises(ValueError, match="validation"):
        fp8.validation_gate(cfg, baseline, baseline | {"precision": "fp8"})


@pytest.mark.parametrize("bad", [None, True, "1.2", math.nan, math.inf, -math.inf, -0.1, 10**400])
def test_invalid_loss_in_either_arm_is_not_a_pass(bad):
    cfg = fp8.FP8TrainingConfig("m6", steps=50)
    for a, b in [(bad, 1), (1, bad)]:
        with pytest.raises(ValueError):
            fp8.validation_gate(cfg, receipt("fp16", a), receipt("fp8", b))


def test_cli_plan_uses_only_stdlib():
    out = subprocess.check_output(
        [
            sys.executable,
            "-IS",
            str(SCRIPTS / "fp8_training_recipe.py"),
            "plan",
            "blackwell",
            "--amax-history",
            "4",
        ]
    )
    assert json.loads(out) == fp8.FP8TrainingConfig("blackwell", amax_history=4).plan()


def test_cli_custom_schedule(capsys):
    assert fp8.main(["plan", "m6", "--steps", "20", "--eval-every", "4", "--seed", "0"]) == 0
    assert (
        json.loads(capsys.readouterr().out)
        == fp8.FP8TrainingConfig("m6", steps=20, eval_every=4, seed=0).plan()
    )


def test_cli_gate_reports_pass_drift_and_invalid_input(tmp_path, capsys):
    a, b = tmp_path / "fp16.json", tmp_path / "fp8.json"
    args = ["gate", "m6", str(a), str(b), "--steps", "50"]
    a.write_text(json.dumps(receipt("fp16", 1)))
    for loss, status in [(1.03, 0), (1.04, 1)]:
        b.write_text(json.dumps(receipt("fp8", loss)))
        assert fp8.main(args) == status
        assert json.loads(capsys.readouterr().out)["passed"] == (status == 0)
    # This decimal would round to 1.03 if the CLI first parsed it as a binary float.
    b.write_text(json.dumps(receipt("fp8", 1.03)).replace("1.03", "1.0300000000000001"))
    assert fp8.main(args) == 1
    for invalid in ["{", json.dumps(receipt("fp8"))]:
        b.write_text(invalid)
        with pytest.raises(SystemExit) as exc:
            fp8.main(args)
        assert exc.value.code == 2
