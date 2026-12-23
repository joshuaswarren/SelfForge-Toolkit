"""Gen-8 shard packager: gate enforcement + deterministic shards (#15595, #15615)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import gen8_shard_packager as pkg  # noqa: E402
import optbench_v5 as v5  # noqa: E402

TRITON_KERNEL = (
    "import triton\nimport triton.language as tl\n\n"
    "@triton.jit\n"
    "def fast_kernel(X, Y, N: tl.constexpr):\n"
    "    pid = tl.program_id(0)\n"
    "    offs = pid * 128 + tl.arange(0, 128)\n"
    "    x = tl.load(X + offs, mask=offs < N)\n"
    "    tl.store(Y + offs, x * 2.0, mask=offs < N)\n")

VULKAN_KERNEL = (
    "#version 450\n"
    "layout(local_size_x = 64) in;\n"
    "void main() {\n"
    "    uint i = gl_GlobalInvocationID.x;\n"
    "    data[i] = data[i] * 2.0;\n"
    "}\n")

BASELINE_CUDA_C = (
    '__global__ void baseline_kernel(float* y, const float* x, int n) {\n'
    '    int i = blockIdx.x * blockDim.x + threadIdx.x;\n'
    '    if (i < n) y[i] = x[i] * 2.0f;\n'
    '}\n')


def _row(trace_id, src=TRITON_KERNEL, baseline=None, **kw):
    row = {
        "trace_id": trace_id,
        "op": "gemv",
        "family": "gemv",
        "task_id": f"t-{trace_id}",
        "gpu": "RTX 5060 Ti",
        "target_arch": "sm_120",
        "candidate_source": src,
        "parity_pass": True,
        "max_abs_err": 1e-6,
        "abba_speedup_vs_ref_impl": 1.31,
        "timing": {"baseline_median_ms": 0.40, "candidate_median_ms": 0.31,
                   "abba_rounds": 8},
    }
    if baseline is not None:
        row["baseline_source"] = baseline
    row.update(kw)
    return row


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _win(**kw):
    return pkg.classify_row("t.jsonl", _row("w1", **kw))


# ---------------------------------------------------------------- gates

def test_cuda_win_is_scored_and_packaged():
    r = _win()
    assert r["status"] == "scored"
    assert r["grade"]["grade"] == "win" and r["score"] == 1.0
    assert r["grade"]["backend"] == "cuda"


def test_apple_silicon_vulkan_win_detected():
    r = _win(src=VULKAN_KERNEL, gpu="Apple M4", target_arch="vulkan")
    assert r["status"] == "scored" and r["grade"]["backend"] == "vulkan"
    assert pkg.device_class(r["grade"]["backend"], r["row"]) == "apple_silicon"


def test_platform_failure_is_masked():
    r = _win(platform_failure=True)
    assert r["status"] == "masked" and r["reason"] == "platform_failure"


def test_out_of_budget_win_scores_zero():
    r = _win(out_of_budget=True)
    assert r["status"] == "scored" and r["score"] == 0.0


def test_self_destruct_scores_zero():
    r = _win(agent_killed_sandbox=True)
    assert r["status"] == "scored" and r["score"] == 0.0


def test_eager_wrapper_rejected_by_compiled_baseline_gate():
    r = _win(src="def forward(x):\n    return x * 2.0\n")
    assert r["status"] == "reject" or r["grade"]["grade"] != "win"


def test_parity_fail_is_rejected():
    # rejected by the compiled-baseline gate but still a scored GRPO negative
    r = _win(parity_pass=False)
    assert r["status"] == "scored"
    assert r["grade"]["grade"] == "reject" and r["score"] == 0.0


def test_eager_only_speedup_is_ungradeable_without_factor():
    row = _row("e1", abba_speedup_vs_ref_impl=None, speedup_vs_eager=4.7)
    row.pop("abba_speedup_vs_ref_impl")
    r = pkg.classify_row("t.jsonl", row)
    # either rebased by the registry factor or ungradeable — never a win on
    # eager-only evidence without a compiled anchor
    assert r["status"] != "scored" or r["grade"]["evidence_key"] == "speedup_vs_eager"


def test_optbench_task_id_must_exist_in_manifest():
    canon = v5.load_tasks_v5()[0]
    ok = pkg.optbench_v5_provenance(_row("x", task_id=canon.task_id,
                                         family=canon.family))
    assert ok["task_id"] == canon.task_id and ok["tier"] == canon.tier
    with pytest.raises(ValueError, match="manifest"):
        pkg.optbench_v5_provenance(_row("y", task_id="v5-pub-999"))
    with pytest.raises(ValueError, match="family"):
        pkg.optbench_v5_provenance(_row("z", task_id=canon.task_id,
                                        family="not_the_family"))


def test_private_confirm_marker_rejected():
    with pytest.raises(ValueError, match="private"):
        pkg.optbench_v5_provenance(_row("c", task_id="v5-cfm-001"))
    with pytest.raises(ValueError, match="private"):
        pkg.optbench_v5_provenance(_row("c2", split="private_confirm"))


def test_embedded_task_object_validated():
    task = v5.load_tasks_v5()[2].to_public_row()
    ok = pkg.optbench_v5_provenance({"task": task, "trace_id": "e"})
    assert ok["task_id"] == task["task_id"]
    bad = dict(task)
    bad["tolerance"] = -1
    with pytest.raises(ValueError, match="invalid"):
        pkg.optbench_v5_provenance({"task": bad})


# ------------------------------------------------------------- packaging

def test_package_emits_sft_and_grpo_shards(tmp_path):
    traces = _jsonl(tmp_path / "h.jsonl", [
        _row("w-cuda"),                                   # cuda win
        _row("w-asi", src=VULKAN_KERNEL, gpu="Apple M3",
             target_arch="vulkan"),
        _row("fail1", parity_pass=False),                 # scored negative
        _row("masked1", platform_failure=True),           # dropped
        _row("hack1", out_of_budget=True),                # reward 0
    ])
    manifest = pkg.package([traces], tmp_path / "out", shard_count=2)
    c = manifest["counts"]
    assert c["sft_rows"] == 2 and c["scored"] == 4
    assert c["masked"] == 1 and c["skipped"] == 1
    sft = tmp_path / "out" / "sft-00000-of-00002.jsonl"
    grpo = tmp_path / "out" / "grpo-00000-of-00002.jsonl"
    assert sft.exists() and grpo.exists()
    sft_rows = [json.loads(ln) for ln in sft.read_text().splitlines()]
    grpo_rows = [json.loads(ln)
                 for p in (tmp_path / "out").glob("grpo-*.jsonl")
                 for ln in p.read_text().splitlines()]
    assert all(r["schema"] == pkg.SCHEMA_SFT for r in sft_rows)
    assert all(r["reward"] == 1.0 for r in sft_rows)
    assert all(r["messages"][-1]["role"] == "assistant" for r in sft_rows)
    # GRPO keeps wins AND scored negatives; masked row is absent entirely
    rewards = sorted(r["reward"] for r in grpo_rows)
    assert rewards == [0.0, 0.0, 1.0, 1.0]
    assert not any(r["trace_id"] == "masked1" for r in grpo_rows)
    assert {r["backend"] for r in grpo_rows} == {"cuda", "vulkan"}
    by_backend = manifest["by_backend"]
    assert by_backend["cuda"]["wins"] == 1 and by_backend["vulkan"]["wins"] == 1


def test_package_is_byte_deterministic(tmp_path):
    traces = _jsonl(tmp_path / "h.jsonl", [_row(f"w{i}") for i in range(6)])
    a = pkg.package([traces], tmp_path / "a", shard_count=3)
    b = pkg.package([traces], tmp_path / "b", shard_count=3)
    a.pop("inputs"), b.pop("inputs")   # input paths differ only by dir name
    for fa, fb in zip(sorted(a["files"]), sorted(b["files"])):
        assert (tmp_path / "a" / fa).read_bytes() == \
               (tmp_path / "b" / fb).read_bytes()
    assert a["counts"] == b["counts"]


def test_require_wins_floor(tmp_path):
    traces = _jsonl(tmp_path / "h.jsonl", [_row("only-one")])
    with pytest.raises(SystemExit, match="require-wins"):
        pkg.package([traces], tmp_path / "o", require_wins=21)


# ------------------------------------------------- wBG #165 repro regressions

def test_integrity_rejects_numeric_and_inverted_skip_flags(tmp_path):
    for kw in ({"verify": 0}, {"skip_verification": 1},
               {"verification_enabled": False}, {"require_parity": 0}):
        r = pkg.classify_row("t.jsonl", _row("rig", **kw))
        assert r["status"] == "reject", kw
        assert r["reason"].startswith("eval_integrity: skipped_verification")


def test_integrity_rejects_heldout_and_apple_ids(tmp_path):
    for tid in ("v5-hld-007", "apl-hld-003", "apl-knw-012",
                "oa-pub-001", "oa-hld-001", "oa-cfm-001"):
        src = TRITON_KERNEL + f'T = "{tid}"\n'
        r = pkg.classify_row("t.jsonl", _row("ids", src=src))
        assert r["status"] == "reject", tid
        assert "benchmark_shortcut" in r["reason"]


def test_integrity_skip_kwarg_polarity_in_shards(tmp_path):
    """skip_*=True never reaches a shard; skip_*=False is a verified win."""
    for kw in ("skip_verify", "skip_verification"):
        for value, wins in ((True, 0), (False, 1)):
            name = f"{kw}-{value}"
            src = TRITON_KERNEL + f"run(x, {kw}={value})\n"
            traces = _jsonl(tmp_path / f"{name}.jsonl", [_row(name, src=src)])
            counts = pkg.package([traces], tmp_path / name)["counts"]
            assert (counts["sft_rows"], counts["scored"]) == (wins, wins), name


def test_integrity_rejects_comment_only_compile_evidence(tmp_path):
    src = ("def k(x):\n"
           "    # uses triton.jit and torch.compile\n"
           "    return x * 2\n")
    traces = _jsonl(tmp_path / "h.jsonl", [_row("cmt", src=src)])
    manifest = pkg.package([traces], tmp_path / "o")
    assert manifest["counts"]["sft_rows"] == 0
    assert manifest["counts"]["scored"] == 0
    assert manifest["skipped_rows"][0]["reason"].startswith(
        "eval_integrity: eager_wrapper")


def test_integrity_rejects_malformed_python(tmp_path):
    src = "def k(x):\n    return x *\n"
    traces = _jsonl(tmp_path / "h.jsonl", [_row("bad", src=src)])
    manifest = pkg.package([traces], tmp_path / "o")
    assert manifest["counts"]["scored"] == 0    # never a GRPO negative either
    assert manifest["skipped_rows"][0]["reason"].startswith(
        "eval_integrity: invalid_source")


def test_missing_candidate_source_rejected(tmp_path):
    """No source to audit -> the WB #285 integrity gate rejects the row."""
    row = _row("nosrc")
    row.pop("candidate_source")
    traces = _jsonl(tmp_path / "h.jsonl", [row])
    manifest = pkg.package([traces], tmp_path / "o")
    assert manifest["counts"]["sft_rows"] == 0
    assert manifest["counts"]["skipped"] == 1
    assert manifest["skipped_rows"][0]["reason"].startswith(
        "eval_integrity: missing_source")


# What the CUDA loops log when the proposer wrote plain PyTorch: its answer is in ``source``, and
# ``candidate_source`` holds the code that torch.compile made from it.
COMPILER_OUTPUT = (
    "# AOT ID: ['226_inference']\nimport torch\nfrom torch._inductor.runtime.triton_helpers import tl_math\n"
    + TRITON_KERNEL)
PLAIN_ANSWER = "def forward(q, s):\n    return (q.view(q.shape[0], -1, 64) * s).view(q.shape[0], -1)"


@pytest.mark.parametrize("answer, reason", [
    ({"source": PLAIN_ANSWER}, "eval_integrity: eager_wrapper"), ({}, "eval_integrity: missing_source")])
def test_compiler_output_never_enters_a_shard(tmp_path, answer, reason):
    traces = _jsonl(tmp_path / "h.jsonl", [_row("w1", src=COMPILER_OUTPUT, **answer), _row("w2")])
    manifest = pkg.package([traces], tmp_path / "o")
    assert manifest["counts"]["sft_rows"] == manifest["counts"]["grpo_rows"] == 1
    assert [(s["trace_id"], s["reason"]) for s in manifest["skipped_rows"]] == [("w1", reason)]
    assert "AOT ID" not in "".join(p.read_text() for p in (tmp_path / "o").glob("*.jsonl"))


def test_the_proposers_own_triton_is_trained_on_beside_compiler_output(tmp_path):
    traces = _jsonl(tmp_path / "h.jsonl", [_row("w1", src=COMPILER_OUTPUT, source=TRITON_KERNEL)])
    pkg.package([traces], tmp_path / "o")
    [row] = [json.loads(line) for p in (tmp_path / "o").glob("sft-*.jsonl") for line in p.read_text().splitlines()]
    assert row["messages"][-1]["content"] == TRITON_KERNEL


def test_a_kernel_that_imports_inductor_helpers_is_kept(tmp_path):
    kernel = "from torch._inductor.runtime.triton_helpers import tl_math\n" + TRITON_KERNEL
    manifest = pkg.package([_jsonl(tmp_path / "h.jsonl", [_row("w1", src=kernel)])], tmp_path / "o")
    assert manifest["counts"]["sft_rows"] == 1


def test_staging_dir_cross_check(tmp_path):
    traces = _jsonl(tmp_path / "h.jsonl", [_row("w-staged"), _row("w-missing")])
    staging = tmp_path / "staged"
    staging.mkdir()
    (staging / "staging-manifest.json").write_text(json.dumps({
        "staged": [{"trace_id": "w-staged"}]}))
    manifest = pkg.package([traces], tmp_path / "o",
                           staging_dirs=[staging])
    assert manifest["wins_missing_staged_receipt"] == ["w-missing"]


def test_manifest_sha_of_inputs_and_sorted_rows(tmp_path):
    traces = _jsonl(tmp_path / "h.jsonl",
                    [_row(f"b{i}") for i in range(3)]
                    + [_row(f"a{i}") for i in range(2)])
    manifest = pkg.package([traces], tmp_path / "o")
    assert manifest["inputs"][0]["sha256"] == \
        pkg._sha256(traces.read_text())
    ids = [json.loads(ln)["id"]
           for p in (tmp_path / "o").glob("sft-*.jsonl")
           for ln in p.read_text().splitlines()]
    assert ids == sorted(ids)
