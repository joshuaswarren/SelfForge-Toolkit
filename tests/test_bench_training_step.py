"""Tests for scripts/bench_training_step.py and specs/training_step_microbench_receipt.schema.json."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import warnings
from pathlib import Path

import jsonschema
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "bench_training_step.py"
SCHEMA_PATH = ROOT / "specs" / "training_step_microbench_receipt.schema.json"

sys.path.insert(0, str(ROOT / "scripts"))


def load_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def test_receipt_schema_is_valid_draft_2020_12() -> None:
    schema = load_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    assert schema["properties"]["schema"]["const"] == "selfforge-training-step-microbench/1"


def test_cli_cpu_run_writes_schema_validated_receipt_and_passes_gate(tmp_path: Path) -> None:
    out_path = tmp_path / "cpu-receipt.json"
    proc = run_cli("--device", "cpu", "--seed", "42", "--steps", "3", "--warmup-steps", "1", "--out", str(out_path))
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert out_path.is_file()

    receipt = json.loads(out_path.read_text(encoding="utf-8"))
    schema = load_schema()
    jsonschema.validate(receipt, schema, cls=jsonschema.Draft202012Validator)

    assert receipt["verdict"] == "PASS"
    assert receipt["device"] == "cpu"
    assert receipt["device_info"]["backend"] == "cpu"
    assert receipt["device_info"]["available"] is True
    assert receipt["pytorch_version"] == torch.__version__
    assert len(receipt["tested_commit"]) == 40
    assert receipt["seed"] == 42
    assert receipt["unsupported_ops"] == []
    assert receipt["cpu_fallback_ops"] == []
    assert receipt["failure_reasons"] == []

    for name in ("qlora", "grpo"):
        w = receipt["workloads"][name]
        assert w["status"] == "pass"
        assert w["steps"] == 3
        assert len(w["step_times_ms"]) == 3
        assert w["median_step_time_ms"] > 0
        assert w["tokens_per_second"] > 0
        assert isinstance(w["peak_memory_bytes"], int) and w["peak_memory_bytes"] >= 0
        assert len(w["per_step_loss"]) == 3
        assert w["loss_diverged"] is False
        assert w["unsupported_ops"] == []
        assert w["cpu_fallback_ops"] == []
        assert w["executed_device"] == "cpu"
        assert w["observed_op_count"] >= 1
        assert w["error"] is None

    check = run_cli("--check", str(out_path))
    assert check.returncode == 0, f"stdout={check.stdout}\nstderr={check.stderr}"


def test_fixed_seed_determinism_on_cpu(tmp_path: Path) -> None:
    r1_path = tmp_path / "run1.json"
    r2_path = tmp_path / "run2.json"
    p1 = run_cli("--device", "cpu", "--seed", "123", "--steps", "2", "--warmup-steps", "1", "--out", str(r1_path))
    p2 = run_cli("--device", "cpu", "--seed", "123", "--steps", "2", "--warmup-steps", "1", "--out", str(r2_path))
    assert p1.returncode == 0, p1.stderr
    assert p2.returncode == 0, p2.stderr

    r1 = json.loads(r1_path.read_text(encoding="utf-8"))
    r2 = json.loads(r2_path.read_text(encoding="utf-8"))
    assert r1["workloads"]["qlora"]["per_step_loss"] == pytest.approx(r2["workloads"]["qlora"]["per_step_loss"], rel=0, abs=1e-6)
    assert r1["workloads"]["grpo"]["per_step_loss"] == pytest.approx(r2["workloads"]["grpo"]["per_step_loss"], rel=0, abs=1e-6)


def test_negative_control_cli_accepts_honest_and_rejects_both_faults(tmp_path: Path) -> None:
    report_path = tmp_path / "neg-control.json"
    proc = run_cli("--negative-control", "--out", str(report_path))
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert report_path.is_file()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["controls"]["honest"]["accepted"] is True
    assert report["controls"]["honest"]["reasons"] == []
    assert report["controls"]["silent_cpu_fallback"]["accepted"] is False
    assert any("cpu" in r.lower() or "fallback" in r.lower() for r in report["controls"]["silent_cpu_fallback"]["reasons"])
    assert report["controls"]["diverged_loss"]["accepted"] is False
    assert any("diverg" in r.lower() or "loss" in r.lower() for r in report["controls"]["diverged_loss"]["reasons"])


@pytest.mark.parametrize("bad_device", ["cuda:99", "hip:99", "mps:99", "xpu:99", "meta", "bogus_accelerator"])
def test_unavailable_device_exits_nonzero_and_never_passes(bad_device: str, tmp_path: Path) -> None:
    out_path = tmp_path / f"unavail-{bad_device.replace(':', '_')}.json"
    proc = run_cli("--device", bad_device, "--out", str(out_path))
    assert proc.returncode != 0, f"unavailable device {bad_device!r} must exit non-zero"
    assert out_path.is_file()

    receipt = json.loads(out_path.read_text(encoding="utf-8"))
    schema = load_schema()
    jsonschema.validate(receipt, schema, cls=jsonschema.Draft202012Validator)
    assert receipt["verdict"] == "FAIL"
    assert receipt["device_info"]["available"] is False
    assert len(receipt["failure_reasons"]) >= 1

    check = run_cli("--check", str(out_path))
    assert check.returncode != 0


def test_gate_rejects_silent_fallback_variants_diverged_loss_and_tampering() -> None:
    import bench_training_step as mod

    honest = mod.run_benchmark(device="cpu", seed=42, steps=2, warmup_steps=1)
    ok, reasons = mod.evaluate_receipt(honest)
    assert ok is True and reasons == []

    # 1. Silent CPU fallback: non-CPU device with recorded cpu_fallback_ops while claiming PASS
    fb_ops = copy.deepcopy(honest)
    fb_ops["device"] = "cuda:0"
    fb_ops["device_info"] = {
        "requested": "cuda:0",
        "resolved": "cuda:0",
        "backend": "cuda",
        "available": True,
        "device_name": "synthetic-gpu",
    }
    fb_ops["workloads"]["qlora"]["executed_device"] = "cuda:0"
    fb_ops["workloads"]["grpo"]["executed_device"] = "cuda:0"
    fb_ops["workloads"]["qlora"]["cpu_fallback_ops"] = ["aten.index.Tensor"]
    fb_ops["cpu_fallback_ops"] = ["aten.index.Tensor"]
    ok, reasons = mod.evaluate_receipt(fb_ops)
    assert ok is False
    assert any("fallback" in r.lower() for r in reasons)

    # 2. Silent CPU fallback: non-CPU device where executed_device quietly downgraded to cpu with empty fallback list
    fb_downgrade = copy.deepcopy(honest)
    fb_downgrade["device"] = "hip:0"
    fb_downgrade["device_info"] = {
        "requested": "hip:0",
        "resolved": "cuda:0",
        "backend": "hip",
        "available": True,
        "device_name": "synthetic-hip",
    }
    fb_downgrade["workloads"]["qlora"]["executed_device"] = "cpu"
    fb_downgrade["workloads"]["grpo"]["executed_device"] = "cuda:0"
    ok, reasons = mod.evaluate_receipt(fb_downgrade)
    assert ok is False
    assert any("cpu" in r.lower() or "device" in r.lower() for r in reasons)

    # 3. Diverged finite loss (even when loss_diverged flag lies and says False)
    div_qlora = copy.deepcopy(honest)
    div_qlora["workloads"]["qlora"]["per_step_loss"] = [5.5, 89.2]
    div_qlora["workloads"]["qlora"]["loss_initial"] = 5.5
    div_qlora["workloads"]["qlora"]["loss_final"] = 89.2
    div_qlora["workloads"]["qlora"]["loss_diverged"] = False
    ok, reasons = mod.evaluate_receipt(div_qlora)
    assert ok is False
    assert any("diverg" in r.lower() for r in reasons)

    # 4. Diverged GRPO loss
    div_grpo = copy.deepcopy(honest)
    div_grpo["workloads"]["grpo"]["per_step_loss"] = [0.0, 42.5]
    div_grpo["workloads"]["grpo"]["loss_initial"] = 0.0
    div_grpo["workloads"]["grpo"]["loss_final"] = 42.5
    ok, reasons = mod.evaluate_receipt(div_grpo)
    assert ok is False
    assert any("diverg" in r.lower() for r in reasons)

    # 5. Non-finite NaN loss
    nan_loss = copy.deepcopy(honest)
    nan_loss["workloads"]["qlora"]["per_step_loss"] = [5.5, float("nan")]
    nan_loss["workloads"]["qlora"]["loss_final"] = float("nan")
    ok, reasons = mod.evaluate_receipt(nan_loss)
    assert ok is False

    # 6. Unsupported op
    unsup = copy.deepcopy(honest)
    unsup["workloads"]["grpo"]["unsupported_ops"] = ["aten.scatter_add.default"]
    unsup["unsupported_ops"] = ["aten.scatter_add.default"]
    ok, reasons = mod.evaluate_receipt(unsup)
    assert ok is False

    # 7. Tampered tokens_per_second
    tampered_tps = copy.deepcopy(honest)
    tampered_tps["workloads"]["qlora"]["tokens_per_second"] = 999999999.0
    ok, reasons = mod.evaluate_receipt(tampered_tps)
    assert ok is False

    # 8. Extra unknown field refused by schema
    extra = copy.deepcopy(honest)
    extra["unexpected_claim"] = "2x faster"
    ok, reasons = mod.evaluate_receipt(extra)
    assert ok is False


def test_qlora_only_updates_lora_adapters_and_keeps_nf4_base_frozen() -> None:
    import bench_training_step as mod

    torch.manual_seed(42)
    model = mod.TinyQLoRALM(device=torch.device("cpu"))
    packed_before = {
        name: buf.detach().clone()
        for name, buf in model.named_buffers()
        if name.endswith("packed_weight")
    }
    assert len(packed_before) >= 6
    lora_before = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if p.requires_grad
    }
    assert len(lora_before) >= 12
    assert all("lora_" in name for name in lora_before)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    input_ids = torch.randint(0, model.vocab_size, (4, 16))
    loss = mod.qlora_train_step(model, opt, input_ids)
    assert torch.isfinite(loss)

    for name, before in packed_before.items():
        after = dict(model.named_buffers())[name]
        assert torch.equal(before, after), f"frozen NF4 buffer {name} changed"

    changed = sum(
        1
        for name, before in lora_before.items()
        if not torch.equal(before, dict(model.named_parameters())[name])
    )
    assert changed > 0, "QLoRA step did not update any LoRA parameter"


def test_op_device_auditor_catches_cpu_fallback_ops_and_warnings() -> None:
    import bench_training_step as mod

    # When target is non-CPU ("cuda"), running tensors on CPU must flag CPU fallback ops.
    auditor = mod.OpDeviceAuditor(target_device=torch.device("cuda", 0))
    with auditor:
        a = torch.randn(4, 4)
        b = torch.randn(4, 4)
        _ = a @ b
        warnings.warn("The operator 'aten::fake_op' is not currently implemented for the MPS device and will fall back to CPU.")

    assert auditor.observed_op_count >= 1
    assert len(auditor.cpu_fallback_ops) >= 1
    assert any("aten.mm" in op or "fake_op" in op for op in auditor.cpu_fallback_ops)


def test_grpo_updates_policy_and_keeps_reference_frozen() -> None:
    import bench_training_step as mod

    torch.manual_seed(7)
    device = torch.device("cpu")
    policy = mod.TinyQLoRALM(device=device)
    ref = copy.deepcopy(policy).eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    policy_before = {n: p.detach().clone() for n, p in policy.named_parameters() if p.requires_grad}
    ref_before = {n: p.detach().clone() for n, p in ref.named_parameters()}
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=1e-2)

    sequences = torch.randint(0, policy.vocab_size, (8, 24))
    mask = torch.zeros(8, 23, dtype=torch.float32)
    mask[:, 7:] = 1.0
    rewards = torch.tensor([[0.0, 0.25, 0.75, 1.0], [1.0, 0.5, 0.0, 0.25]], dtype=torch.float32)
    adv = ((rewards - rewards.mean(dim=-1, keepdim=True)) / rewards.std(dim=-1, keepdim=True, unbiased=False)).reshape(8, 1)
    with torch.no_grad():
        ref_logp = mod._sequence_log_probs(ref, sequences).detach()
        old_logp = mod._sequence_log_probs(policy, sequences).detach()

    loss = mod.grpo_train_step(policy, opt, sequences, mask, old_logp, ref_logp, adv)
    assert torch.isfinite(loss)
    assert any(not torch.equal(before, dict(policy.named_parameters())[n]) for n, before in policy_before.items())
    assert all(torch.equal(before, dict(ref.named_parameters())[n]) for n, before in ref_before.items())


def test_single_step_zero_warmup_and_strict_json_check(tmp_path: Path) -> None:
    out_path = tmp_path / "one-step.json"
    proc = run_cli("--device", "cpu", "--steps", "1", "--warmup-steps", "0", "--out", str(out_path))
    assert proc.returncode == 0, proc.stderr
    receipt = json.loads(out_path.read_text(encoding="utf-8"))
    assert receipt["verdict"] == "PASS"
    assert receipt["workloads"]["qlora"]["observed_op_count"] >= 1
    assert receipt["workloads"]["grpo"]["observed_op_count"] >= 1

    # Strict JSON parser in --check must refuse raw NaN tokens.
    nan_path = tmp_path / "nan-receipt.json"
    nan_path.write_text('{"verdict": "PASS", "loss": NaN}\n', encoding="utf-8")
    check_nan = run_cli("--check", str(nan_path))
    assert check_nan.returncode != 0


def test_workflow_runs_g65_benchmark_and_negative_control_on_cpu() -> None:
    wf = (ROOT / ".github" / "workflows" / "g65-training-step-microbench.yml").read_text(encoding="utf-8")
    assert "scripts/bench_training_step.py" in wf
    assert "--device cpu" in wf
    assert "--negative-control" in wf
    assert "--check" in wf
    assert "tests/test_bench_training_step.py" in wf

