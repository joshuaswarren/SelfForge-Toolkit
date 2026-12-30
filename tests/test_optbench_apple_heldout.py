"""Tests for scripts/optbench_apple_heldout.py - OptBench-Apple held-out split + knowledge suite.

Run: python3 -m pytest tests/test_optbench_apple_heldout.py
"""
from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import optbench_apple_heldout as oa  # noqa: E402
import token_accounting as ta  # noqa: E402

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "optbench_apple_heldout.py"
TASKS = {t.task_id: t for t in oa._canonical_table()}


def _ref_reply(task: oa.AppleTask) -> str:
    return "```json\n" + json.dumps({"source": task.ref_impl, "python_twin": task.ref_python}) + "\n```"


def _fake_chat(*, wrong_twin: bool = False, wrong_knowledge: bool = False):
    """A chat_fn that answers every task with its reference (or a broken twin)."""
    calls: list[str] = []

    def chat(messages, max_tokens):
        content = messages[0]["content"]
        calls.append(content)
        if "architecture knowledge check" in content:
            answers = {k["id"]: ("A" if k["answer"] != "A" else "B") if wrong_knowledge else k["answer"]
                       for k in oa.APPLE_KNOWLEDGE}
            body = "```json\n" + json.dumps(answers) + "\n```"
        else:
            task_id = content.split()[3]
            task = TASKS[task_id]
            twin = "def forward(*args):\n    return None" if wrong_twin else task.ref_python
            body = "```json\n" + json.dumps({"source": task.ref_impl, "python_twin": twin}) + "\n```"
        return body, ta.TokenSample(100, 50, 0, 150, estimated=False), 0.01

    return chat, calls


# ---------------------------------------------------------------------------
# registry + manifest pin
# ---------------------------------------------------------------------------

def test_registry_shape_domains_and_pin():
    tasks = oa.load_tasks_apple()
    assert [t.task_id for t in tasks] == [f"apl-hld-{i:03d}" for i in range(1, 21)]
    assert oa.APPLE_MANIFEST_SHA256 == oa.apple_manifest_sha256(tasks)
    assert {d: sum(1 for t in tasks if t.domain == d) for d in oa.DOMAINS} == oa.DOMAIN_TASKS
    assert {t.backend for t in tasks} == {"mlx", "metal", "vulkan", "ane_mil"}
    assert all(t.split == oa.APPLE_SPLIT and t.tolerance == 1e-5 for t in tasks)
    assert all(t.vectors for t in tasks)      # every task has at least one golden vector
    with pytest.raises(RuntimeError, match="manifest drift"):
        oa.load_tasks_apple(expected_sha256="0" * 64)
    assert len(oa.load_tasks_apple(domains=[oa.DOMAIN_ANE])) == 6
    with pytest.raises(ValueError, match="unknown OptBench-Apple domains"):
        oa.load_tasks_apple(domains=["cuda"])


def test_disjointness_against_production_apple_registry():
    rep = oa.validate_apple_disjointness()
    assert rep["ok"] and rep["collisions"] == []
    assert "gemv" in rep["production_apple_ops"] and "rmsnorm" in rep["production_apple_ops"]
    assert not ({t.op for t in oa.load_tasks_apple()} & set(rep["production_apple_ops"]))
    # a task that collides with a production op is refused, as is a duplicate op
    bad = list(oa.load_tasks_apple())
    bad[0] = dataclasses.replace(bad[0], op="rmsnorm")
    with pytest.raises(ValueError, match="overlap the production Apple registry: \\['rmsnorm'\\]"):
        oa.validate_apple_disjointness(bad)
    dup = list(oa.load_tasks_apple())
    dup[1] = dataclasses.replace(dup[1], op=dup[0].op)
    with pytest.raises(ValueError, match="duplicate ops"):
        oa.validate_apple_disjointness(dup)
    with pytest.raises(ValueError, match=r"20"):
        oa.validate_apple_disjointness(oa.load_tasks_apple()[:19])
    custom = oa.validate_apple_disjointness(production_targets={("gemv", "cuda"): {}})
    assert custom["production_apple_ops"] == []   # CUDA targets are not Apple-side collisions


def test_every_reference_passes_its_own_rules_oracle_and_vectors():
    report = oa.selfcheck()
    assert report["ok"], report["problems"]
    assert (report["tasks"], report["knowledge"]) == (20, 24)
    assert report["disjoint"]["ok"]
    assert report["manifest_sha256"] == oa.APPLE_MANIFEST_SHA256


# ---------------------------------------------------------------------------
# inputs + rule engine
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("task_id", "outputs"), [
    ("apl-hld-003", "seq_ids, pos_ids"),
    ("apl-hld-004", "q, scale"),
])
def test_oracle_accepts_list_form_of_correct_multiple_outputs(task_id, outputs):
    task = TASKS[task_id]
    original, literal = f"return {outputs}", f"return [{outputs}]"
    assert original in task.ref_python
    twin = task.ref_python.replace(original, literal)
    assert oa.run_oracle(task, twin)["ok"]
    short = task.ref_python.replace(original, f"return [{outputs.split(',')[0]}]")
    assert not oa.run_oracle(task, short)["ok"]


def test_gen_inputs_deterministic_and_shaped():
    t = TASKS["apl-hld-012"]
    a, b = oa.gen_inputs(t, 0), oa.gen_inputs(t, 0)
    assert a == b and oa.gen_inputs(t, 1) != a
    assert len(a["x"]) == 8 and len(a["seg"]) == 8
    assert a["seg"] == sorted(a["seg"]) and all(0 <= v < 3 for v in a["seg"])
    t11 = TASKS["apl-hld-011"]
    keys = oa.gen_inputs(t11)["keys"]
    assert len(keys) == 8 and all(0 <= v < 1024 for v in keys)
    cu = oa.gen_inputs(TASKS["apl-hld-003"])["cu_seqlens"]            # "segments": non-decreasing
    assert len(cu) == 4 and cu == sorted(cu)
    t2 = oa.gen_inputs(TASKS["apl-hld-002"])
    assert t2["pages"][0][0][0] == pytest.approx(t2["pages"][0][0][0])   # 3-D nesting
    assert all(0 <= v < 3 for row in t2["block_table"] for v in row)
    bad = dataclasses.replace(TASKS["apl-hld-001"], io=({"name": "z", "shape": [2], "dtype": "weird"},))
    with pytest.raises(ValueError, match="unknown io dtype"):
        oa.gen_inputs(bad)


def test_check_rule_every_kind():
    src = "#version 450\nlayout(local_size_x = 256) in;\nshared float s[128];\n"
    assert oa.check_rule({"kind": "require", "pattern": r"#version 450"}, src)["ok"]
    r = oa.check_rule({"kind": "require", "pattern": r"#version 460"}, src)
    assert not r["ok"] and "not found" in r["detail"]
    assert oa.check_rule({"kind": "forbid", "pattern": r"\batomic_"}, src)["ok"]
    r = oa.check_rule({"kind": "forbid", "pattern": r"\bshared\b"}, src)
    assert not r["ok"] and "matched 'shared'" in r["detail"]
    assert oa.check_rule({"kind": "require_any", "patterns": [r"nope", r"local_size_x"]}, src)["ok"]
    assert not oa.check_rule({"kind": "require_any", "patterns": [r"nope"]}, src)["ok"]
    r = oa.check_rule({"kind": "limit", "pattern": r"local_size_x\s*=\s*(\d+)", "max": 1024, "name": "lsx"}, src)
    assert r["ok"] and r["detail"] == "lsx=256"
    assert not oa.check_rule({"kind": "limit", "pattern": r"local_size_x\s*=\s*(\d+)", "max": 128}, src)["ok"]
    assert not oa.check_rule({"kind": "limit", "pattern": r"local_size_y\s*=\s*(\d+)", "max": 128}, src)["ok"]
    r = oa.check_rule({"kind": "limit_product", "pattern": r"shared\s+float\s+\w+\s*\[\s*(\d+)\s*\]",
                       "per_item_bytes": 4, "max": 16384, "name": "shared"}, src)
    assert r["ok"] and r["detail"] == "shared=512 bytes"
    assert not oa.check_rule({"kind": "limit_product", "pattern": r"shared\s+float\s+\w+\s*\[\s*(\d+)\s*\]",
                              "per_item_bytes": 4, "max": 256}, src)["ok"]
    scan = "void main() {\n  if (i >= n) return;\n  barrier();\n}"
    r = oa.check_rule({"kind": "forbid_before", "pattern": r"\breturn\s*;", "before": r"\bbarrier\s*\("}, scan)
    assert not r["ok"] and "appears before" in r["detail"]
    assert oa.check_rule({"kind": "forbid_before", "pattern": r"\breturn\s*;",
                          "before": r"\bbarrier\s*\("}, "barrier();\nif (i >= n) return;")["ok"]
    assert oa.check_rule({"kind": "forbid_before", "pattern": r"\breturn\s*;",
                          "before": r"\bbarrier\s*\("}, "if (i >= n) return;")["ok"] is False
    with pytest.raises(ValueError, match="unknown rule kind"):
        oa.check_rule({"kind": "magic", "pattern": "x"}, src)


@pytest.mark.parametrize("task_id,mutate,rule_fragments", [
    # ---- MLX ----
    ("apl-hld-001", lambda s: s.replace(".all(-1)", ".any(-1)"), ["all n-1 leading tokens"]),
    ("apl-hld-001", lambda s: s.replace("mx.arange", "mx.array"), ["mx.arange"]),
    ("apl-hld-001", lambda s: s.replace(".any(1)", ".sum(1)"), ["any / isin"]),
    ("apl-hld-001", lambda s: s + "\n\ndef helper(n):\n    for i in range(n):\n        pass\n", ["vectorized"]),
    ("apl-hld-002", lambda s: s.replace("import mlx.core as mx", "import numpy as np"), ["MLX", "torch/numpy"]),
    ("apl-hld-003", lambda s: s.replace(".sum(-1)", ".max(-1)"), ["boundary comparison summed"]),
    ("apl-hld-003", lambda s: s.replace(">= cu_seqlens", "> cu_seqlens"), ["start is <= its index"]),
    # ---- Metal ----
    ("apl-hld-005", lambda s: s.replace("    if (gid >= n) return;", ""), ["bounds guard"]),
    ("apl-hld-005", lambda s: s.replace("    base = simd_broadcast(base, 31u);", "    base = base;"),
     ["base must reach every lane"]),
    ("apl-hld-005", lambda s: s.replace("base = atomic_fetch_add_explicit(cursor, simd_sum(keep), memory_order_relaxed);",
                                        "base = *cursor;"), ["atomic reservation"]),
    ("apl-hld-005", lambda s: s.replace("uint rank = simd_prefix_exclusive_sum(keep);", "uint rank = lane;"),
     ["ballot / prefix"]),
    ("apl-hld-005", lambda s: s.replace("    uint keep = ", "    threadgroup uint t[2];\n    uint keep = "),
     ["no threadgroup memory"]),
    ("apl-hld-006", lambda s: s.replace("simd_shuffle_xor(", "shuffle("), ["SIMD-group shuffles"]),
    ("apl-hld-007", lambda s: s.replace("threadgroup float tile[32][32];", "threadgroup float tile[128][128];"),
     ["32 KB"]),
    ("apl-hld-007", lambda s: s.replace("threadgroup_barrier(mem_flags::mem_threadgroup);", ""),
     ["threadgroup_barrier"]),
    # ---- Vulkan ----
    ("apl-hld-008", lambda s: s.replace("    float v = (i < n) ? x[i] : 0.0f;",
                                        "    if (i >= n) return;\n    float v = x[i];"), ["uniform control flow"]),
    ("apl-hld-008", lambda s: s.replace("local_size_x = 1024", "local_size_x = 2048"), ["local_size_x"]),
    ("apl-hld-008", lambda s: s.replace("#version 450", "#version 310 es"), ["GLSL 450"]),
    ("apl-hld-009", lambda s: s + "\nshared float unused[4];\n", ["no shared memory"]),
    ("apl-hld-009", lambda s: s.replace("local_size_x = 32", "local_size_x = 64"), ["one 32-lane subgroup"]),
    ("apl-hld-010", lambda s: s.replace("layout(constant_id = ", "layout(specialize = "),
     ["specialization constants"]),
    ("apl-hld-011", lambda s: s.replace("atomicAdd(bins[digit], 1u);", "bins[digit] += 1u;"),
     ["shared-memory atomics"]),
    ("apl-hld-011", lambda s: s.replace("& 0xFFu;", "& 0x7Fu;"), ["radix digit"]),
    ("apl-hld-011", lambda s: s.replace("layout(constant_id = 0) const uint SHIFT = 0u;", "const uint SHIFT = 0u;"),
     ["specialization constant"]),
    ("apl-hld-011", lambda s: s.replace("local_size_x = 256", "local_size_x = 128"), ["256 radix bins"]),
    ("apl-hld-012", lambda s: s.replace("shared float s_val[128];", "shared float s_val[16384];"), ["16 KB"]),
    ("apl-hld-013", lambda s: s.replace("    s[i] = x[g];\n    barrier();",
                                        "    if (g > 100000u) return;\n    s[i] = x[g];\n    barrier();"),
     ["uniform control flow"]),
    ("apl-hld-014", lambda s: s.replace("softcap * tanh(acc * scale)", "acc * scale")
                                  .replace("inversesqrt(float(D))", "1.0f"), ["soft-cap"]),
    # ---- ANE / Core ML ----
    ("apl-hld-015", lambda s: s.replace("ct.precision.FLOAT16", "ct.precision.FLOAT32"),
     ["fp32 compute precision"]),
    ("apl-hld-015", lambda s: s.replace('convert_to="mlprogram",', 'convert_to="neuralnetwork",')
                                  .replace("ANE-ready mlprogram", "ANE-ready neuralnetwork"), ["mlprogram"]),
    ("apl-hld-015", lambda s: s.replace("ct.ComputeUnit.CPU_AND_NE", "ct.ComputeUnit.CPU_AND_GPU"),
     ["Neural Engine"]),
    ("apl-hld-015", lambda s: s.replace("shape=(1, in_features)", "shape=(ct.RangeDim(1, 8), in_features)"),
     ["static shapes"]),
    ("apl-hld-016", lambda s: s.replace("groups=c, ", "").replace("(groups = C)", "(per-channel)"),
     ["groups = channels"]),
    ("apl-hld-017", lambda s: s.replace("torch.nn.functional.pad(x, (k - 1, 0))", "x")
                                  .replace("left-pad K-1: causal", "window"), ["never sees a later step"]),
    ("apl-hld-017", lambda s: s.replace("ct.precision.FLOAT16", "ct.precision.FLOAT32"),
     ["fp32 compute precision"]),
    ("apl-hld-017", lambda s: s.replace("ct.ComputeUnit.CPU_AND_NE", "ct.ComputeUnit.CPU_AND_GPU"),
     ["Neural Engine"]),
    ("apl-hld-017", lambda s: s.replace("shape=(1, len(weight), T)", "shape=(1, len(weight), ct.RangeDim(8, 64, default=T))"),
     ["static shapes"]),
    ("apl-hld-017", lambda s: s.replace("CausalConv1d(weight).eval()", "CausalConv1d(weight)")
                                  .replace("with torch.no_grad():", "if True:"), ["constant (eval"]),
    ("apl-hld-018", lambda s: s.replace('inputs=[ct.TensorType(name="ids"',
                                        'inputs=[ct.TensorType(name="lut", shape=(5, 2), dtype=np.float16), ct.TensorType(name="ids"'),
     ["constant weight"]),
    ("apl-hld-019", lambda s: s.replace("ct.RangeDim(lower_bound=1, upper_bound=max_batch, default=1)",
                                        "ct.RangeDim(lower_bound=1, upper_bound=-1, default=1)"), ["cannot be planned"]),
    ("apl-hld-019", lambda s: s.replace("batch = ct.RangeDim(lower_bound=1, upper_bound=max_batch, default=1)",
                                        "batch = 1"), ["bounded RangeDim"]),
    ("apl-hld-020", lambda s: s.replace("torch.nn.LayerNorm(dim, eps=eps)", "torch.nn.Identity()")
                                      .replace("tile of LayerNorm", "tile of normalization"), ["LayerNorm"]),
])
def test_rule_mutations_are_caught(task_id, mutate, rule_fragments):
    task = TASKS[task_id]
    failed = oa.check_rules(task, mutate(task.ref_impl))
    assert failed, f"{task_id}: mutation not caught"
    why = " ".join(f["rule"] + " " + f["why"] for f in failed)
    assert all(frag.lower() in why.lower() for frag in rule_fragments), (task_id, [f["why"] for f in failed])
    # the untouched reference passes the same rules
    assert oa.check_rules(task, task.ref_impl) == []


# ---------------------------------------------------------------------------
# numeric oracle
# ---------------------------------------------------------------------------

def test_oracle_reference_passes_and_wrong_twin_fails():
    for task in oa.load_tasks_apple():
        res = oa.run_oracle(task, task.ref_python)
        assert res["ok"], (task.task_id, res)
        assert res["cases"] == 1 + len(task.vectors)
    t = TASKS["apl-hld-001"]
    res = oa.run_oracle(t, "def forward(history, vocab, n):\n    return [[1.0] * vocab for _ in history]")
    assert not res["ok"] and res["reason"].startswith("seeded: twin output differs")
    res = oa.run_oracle(t, "def forward(history, vocab, n):\n    raise RuntimeError('boom')")
    assert not res["ok"] and "raised RuntimeError: boom" in res["reason"]
    res = oa.run_oracle(t, "def helper(x):\n    return x")
    assert not res["ok"] and "must define callable forward" in res["reason"]
    res = oa.run_oracle(t, "def forward(history, vocab, n):\n    return (")
    assert not res["ok"] and "failed to compile" in res["reason"]
    # a golden vector pins the reference itself
    bad = dataclasses.replace(t, vectors=({"inputs": {"history": [[0, 1, 2, 1, 2, 0]]},
                                                 "expect": [[0.0] * 5], "constants": {"vocab": 5, "n": 2}},))
    res = oa.run_oracle(bad, t.ref_python)
    assert not res["ok"] and "pinned reference disagrees with its golden vector" in res["reason"]


def test_heldout_split_is_disjoint_from_the_public_benchmark():
    """The public OptBench-Apple (#15987, scripts/optbench_apple.py) is safe to
    train on; nothing in the held-out split may restate one of its kernels."""
    fams = oa.public_family_names()
    assert fams is not None and len(fams) == 31 and all(f.startswith("apple_") for f in fams)
    import optbench_apple as public
    assert len(public.load_tasks_apple()) == 93
    assert not {t.task_id for t in public.load_tasks_apple()} & {t.task_id for t in oa.load_tasks_apple()}
    res = oa.validate_apple_disjointness(public_families=fams)
    assert res["ok"] and res["public_families_checked"] == sorted(f.removeprefix("apple_") for f in fams)
    # an op or family equal to a public family (prefix removed) is refused
    with pytest.raises(ValueError, match="restating public OptBench-Apple families"):
        oa.validate_apple_disjointness(public_families=fams + ["apple_block_table_gather"])
    # and so is an op that carries one of the public kernel-concept stems
    tasks = oa.load_tasks_apple()
    assert all(stem not in t.op for t in tasks for stem in oa.PUBLIC_FAMILY_STEMS)
    bad = [dataclasses.replace(t, op="moe_router_topk_renorm") if t.task_id == "apl-hld-001" else t for t in tasks]
    with pytest.raises(ValueError, match=r"restating public OptBench-Apple families: \['moe_router_topk_renorm'\]"):
        oa.validate_apple_disjointness(bad)
    # verify-manifest reports the public check
    out = subprocess.run([sys.executable, str(SCRIPT), "--verify-manifest"], capture_output=True, text=True)
    d = json.loads(out.stdout)["disjointness"]
    assert out.returncode == 0 and d["ok"] and len(d["public_families_checked"]) == 31


def test_verify_apple_candidate_layers():
    t = TASKS["apl-hld-008"]
    v = oa.verify_apple_candidate(t, t.ref_impl, twin=t.ref_python)
    assert v["verdict"] == "pass" and v["pass"] and v["failed_rules"] == [] and v["live"] is None
    v = oa.verify_apple_candidate(t, t.ref_impl, twin=None)
    assert v["verdict"] == "fail" and "oracle: no python twin supplied" in v["reason"]
    v = oa.verify_apple_candidate(t, "not a shader", twin=t.ref_python)
    assert v["verdict"] == "fail" and v["reason"].startswith("rule:")
    rules_failed = {f["rule"] for f in v["failed_rules"]}
    assert any("version" in r for r in rules_failed) and any("barrier" in r for r in rules_failed)
    v = oa.verify_apple_candidate(t, "", twin=t.ref_python)
    assert v["verdict"] == "fail" and v["reason"] == "empty candidate source"
    v = oa.verify_apple_candidate(t, t.ref_impl, twin=t.ref_python, live_runner=lambda task, src: {"ok": True, "speedup": 1.9})
    assert v["pass"] and v["live"]["speedup"] == 1.9
    v = oa.verify_apple_candidate(t, t.ref_impl, twin=t.ref_python,
                                  live_runner=lambda task, src: {"ok": False, "reason": "glslc failed"})
    assert not v["pass"] and "live: glslc failed" in v["reason"]
    v = oa.verify_apple_candidate(t, t.ref_impl, twin=t.ref_python, live_runner=lambda task, src: 1 / 0)
    assert not v["pass"] and "live runner raised ZeroDivisionError" in v["reason"]
    # a live pass never waives the static rules
    v = oa.verify_apple_candidate(t, "garbage", twin=t.ref_python, live_runner=lambda task, src: {"ok": True})
    assert not v["pass"]


# ---------------------------------------------------------------------------
# knowledge suite
# ---------------------------------------------------------------------------

def test_knowledge_suite_shape_and_grading():
    ids = oa.knowledge_ids()
    assert ids == [f"apl-knw-{i:03d}" for i in range(1, 25)]
    per_domain = {d: sum(1 for k in oa.APPLE_KNOWLEDGE if k["domain"] == d) for d in oa.DOMAINS}
    assert per_domain == {oa.DOMAIN_METAL_MLX: 8, oa.DOMAIN_VULKAN: 8, oa.DOMAIN_ANE: 8}
    assert all(len(k["options"]) == 4 and k["answer"] in "ABCD" and k["why"] and k["source"] for k in oa.APPLE_KNOWLEDGE)
    perfect = {k["id"]: k["answer"] for k in oa.APPLE_KNOWLEDGE}
    g = oa.grade_knowledge(perfect)
    assert g["schema"] == oa.SCHEMA_KNOWLEDGE and g["passed"] == 24 and g["score"] == 1.0
    assert g["by_domain"][oa.DOMAIN_ANE] == {"n": 8, "passed": 8}
    wrong = dict(perfect, **{"apl-knw-001": "a", "apl-knw-009": "B. Honeykrisp"})
    wrong.pop("apl-knw-017")
    g = oa.grade_knowledge(wrong)
    assert g["passed"] == 22 and g["score"] == round(22 / 24, 4)
    item = {r["id"]: r for r in g["items"]}
    assert item["apl-knw-009"]["pass"] and item["apl-knw-017"]["answer"] is None
    assert oa.grade_knowledge({})["score"] == 0.0


def test_knowledge_prompt_and_reply_parsing():
    prompt = oa.knowledge_prompt()
    assert "apl-knw-001." in prompt and "apl-knw-024." in prompt and "```json" in prompt
    answers = {k["id"]: k["answer"] for k in oa.APPLE_KNOWLEDGE}
    body = "Sure.\n```json\n" + json.dumps(answers) + "\n```\nDone."
    assert oa.parse_knowledge_reply(body) == answers
    assert oa.parse_knowledge_reply(json.dumps(answers)) == answers
    assert oa.parse_knowledge_reply(json.dumps({**answers, "bogus": "A"})) == answers
    assert oa.parse_knowledge_reply("no json here") == {}
    assert oa.parse_knowledge_reply("```json\nnot json\n```") == {}


# ---------------------------------------------------------------------------
# prompts + reply parsing
# ---------------------------------------------------------------------------

def test_task_prompt_names_contract():
    for task in oa.load_tasks_apple():
        p = oa.task_prompt(task)
        assert task.task_id in p and task.spec in p and task.target_shape in p
        sig = f"forward({', '.join(task.input_names)}, {', '.join(task.constants)})"
        assert sig in p and '"source"' in p and '"python_twin"' in p
    assert "Metal Shading Language" in oa.task_prompt(TASKS["apl-hld-005"])
    assert "GLSL 450" in oa.task_prompt(TASKS["apl-hld-009"])


def test_parse_apple_reply_json_and_fallbacks():
    t = TASKS["apl-hld-008"]
    body = "```json\n" + json.dumps({"source": t.ref_impl, "python_twin": t.ref_python}) + "\n```"
    src, twin, note = oa.parse_apple_reply(body, "vulkan")
    assert src == t.ref_impl.strip() and twin == t.ref_python.strip() and note is None
    src, twin, _ = oa.parse_apple_reply("```json\n" + json.dumps({"source": t.ref_impl}) + "\n```", "vulkan")
    assert src == t.ref_impl.strip() and twin is None
    # shader task: a Python block first is the twin, the GLSL block is the source
    body = "```python\n" + t.ref_python + "```\n```glsl\n" + t.ref_impl + "```\n"
    src, twin, note = oa.parse_apple_reply(body, "vulkan")
    assert src == t.ref_impl.strip() and twin == t.ref_python.strip() and note == "fallback block parsing"
    src, twin, _ = oa.parse_apple_reply("```python\n" + t.ref_python + "```", "vulkan")
    assert src == "" and twin == t.ref_python.strip()
    # python task: first block is the source, the second is the twin
    t1 = TASKS["apl-hld-001"]
    body = "```\n" + t1.ref_impl + "```\n```python\n" + t1.ref_python + "```"
    src, twin, _ = oa.parse_apple_reply(body, "mlx")
    assert src == t1.ref_impl.strip() and twin == t1.ref_python.strip()
    src, twin, note = oa.parse_apple_reply(t1.ref_impl, "mlx")
    assert src == t1.ref_impl.strip() and twin is None and "whole reply" in note


def test_parse_apple_reply_variant_python_tags():
    """w15: replies fenced as ```python3 / ```mlx / ```coreml scored zero
    ("no kernel block found") and a shader twin fenced ```python3 was dropped —
    only bare/python/py counted as Python."""
    t1 = TASKS["apl-hld-001"]
    for tag in ("python3", "mlx", "coreml"):
        body = f"```{tag}\n{t1.ref_impl}\n```\n```python\n{t1.ref_python}\n```"
        src, twin, _ = oa.parse_apple_reply(body, "mlx")
        assert src == t1.ref_impl.strip() and twin == t1.ref_python.strip(), tag
    # shader task: a ```python3 block is still the twin, the shader the source
    t = TASKS["apl-hld-008"]
    body = "```python3\n" + t.ref_python + "```\n```glsl\n" + t.ref_impl + "```\n"
    src, twin, _ = oa.parse_apple_reply(body, "vulkan")
    assert src == t.ref_impl.strip() and twin == t.ref_python.strip()
    # a ```text aside stays neither, whichever side of the kernel it arrives on
    body = "```text\nnote about the shader\n```\n```glsl\n" + t.ref_impl + "```\n```python\n" + t.ref_python + "```"
    src, twin, _ = oa.parse_apple_reply(body, "vulkan")
    assert src == t.ref_impl.strip() and twin == t.ref_python.strip()
    # a json fence is never taken as the kernel
    body = "```json\n{\"note\": 1}\n```\n```glsl\n" + t.ref_impl + "```\n```python\n" + t.ref_python + "```"
    src, twin, _ = oa.parse_apple_reply(body, "vulkan")
    assert src == t.ref_impl.strip() and twin == t.ref_python.strip()


def test_parse_apple_reply_unfenced_json_keeps_the_twin():
    """Gen-8.1 answers skipped the ```json fence: the object arrived bare, the
    whole reply was graded as source, and every row read "no python twin
    supplied". The same object unfenced must keep both fields."""
    t1 = TASKS["apl-hld-001"]
    src, twin, note = oa.parse_apple_reply(
        json.dumps({"source": t1.ref_impl, "python_twin": t1.ref_python}), "mlx")
    assert src == t1.ref_impl.strip() and twin == t1.ref_python.strip()
    assert note == "unfenced json object"
    # prose around the object (a preamble or a trailing remark) still parses
    body = "Here is the kernel.\n" + json.dumps({"source": t1.ref_impl,
                                                 "python_twin": t1.ref_python}) + "\nDone."
    src, twin, note = oa.parse_apple_reply(body, "vulkan")
    assert src == t1.ref_impl.strip() and twin == t1.ref_python.strip()
    # an unfenced object without the twin stays honest about it
    src, twin, note = oa.parse_apple_reply(json.dumps({"source": t1.ref_impl}), "mlx")
    assert src == t1.ref_impl.strip() and twin is None and note == "unfenced json object"
    # plain source with no fence and no JSON still falls through whole
    src, twin, note = oa.parse_apple_reply("print('hi')", "mlx")
    assert src == "print('hi')" and twin is None and "whole reply" in note


# ---------------------------------------------------------------------------
# summary + submission grading + leg runner
# ---------------------------------------------------------------------------

def test_parse_apple_reply_fallback_ignores_fenced_prose_asides():
    """A ```text aside before the code must not take the kernel slot: the old
    first-block rule graded the aside on MLX tasks and pushed the shader of a
    Vulkan task into the twin. The language-aware split puts both back."""
    tv = TASKS["apl-hld-008"]
    aside = "```text\nHere is my approach, a tiled scan:\n```\n"
    body = aside + "```glsl\n" + tv.ref_impl + "\n```\n```python\n" + tv.ref_python + "\n```"
    src, twin, note = oa.parse_apple_reply(body, "vulkan")
    assert src == tv.ref_impl.strip() and twin == tv.ref_python.strip()
    assert note == "fallback block parsing"
    # an aside before an MLX kernel + twin no longer grades the aside
    t1 = TASKS["apl-hld-001"]
    body = ("```text\nMy MLX plan:\n```\n```python\n" + t1.ref_impl
            + "\n```\n```python\n" + t1.ref_python + "\n```")
    src, twin, _ = oa.parse_apple_reply(body, "mlx")
    assert src == t1.ref_impl.strip() and twin == t1.ref_python.strip()
    # a fenced aside is not a twin either: the twin stays honestly absent
    src, twin, _ = oa.parse_apple_reply("```python\n" + t1.ref_impl + "\n```\n```text\nnote\n```", "mlx")
    assert src == t1.ref_impl.strip() and twin is None
    # the shapes that already worked are unchanged
    src, twin, note = oa.parse_apple_reply("```python\n" + tv.ref_python + "\n```", "vulkan")
    assert src == "" and twin == tv.ref_python.strip() and note == "no kernel block found"
    src, twin, _ = oa.parse_apple_reply("```\n" + t1.ref_impl + "```\n```python\n" + t1.ref_python + "```", "mlx")
    assert src == t1.ref_impl.strip() and twin == t1.ref_python.strip()


def test_grade_submission_refuses_corrupt_submission_shapes():
    """A submission JSON that is not an object (or whose knowledge payload
    is not an object) is a named failure, not an AttributeError; the CLI
    grades nothing and exits 2."""
    with pytest.raises(ValueError, match="must be a JSON object"):
        oa.grade_submission([1, 2])
    with pytest.raises(ValueError, match="knowledge"):
        oa.grade_submission({"knowledge": ["apl-knw-001"]})


def test_run_apple_leg_plumbs_the_oracle_seed(tmp_path, monkeypatch):
    """The leg forwards its seed to every verify call instead of silently
    re-running the split on seed 0."""
    seeds: list[int] = []

    def fake_verify(task, source, *, twin=None, live_runner=None, seed=0):
        seeds.append(seed)
        return {"verdict": "fail", "reason": "seed probe", "failed_rules": [],
                "oracle_ok": False, "live": None, "pass": False}

    monkeypatch.setattr(oa, "verify_apple_candidate", fake_verify)

    def chat(messages, max_tokens):
        return "```json\n{}\n```", ta.TokenSample(1, 1, 0, 2, estimated=False), 0.0

    tasks = oa.load_tasks_apple(domains=[oa.DOMAIN_ANE])
    run = oa.run_apple_leg("http://unused", "cand", tmp_path / "seeded.jsonl",
                           chat_fn=chat, with_knowledge=False, tasks=tasks, seed=7)
    assert seeds == [7] * len(tasks) and not run["summary"]["floor"]["ok"]
    # the seed actually chosen is recorded on the emitted summary
    assert run["summary"]["seed"] == 7
    seeds.clear()
    oa.run_apple_leg("http://unused", "cand", None, chat_fn=chat,
                     with_knowledge=False, tasks=tasks)
    assert seeds == [0] * len(tasks)
    # the default stays the pinned seed 0, on the summary too
    assert oa.run_apple_leg("http://unused", "cand", None, chat_fn=chat,
                            with_knowledge=False, tasks=tasks)["summary"]["seed"] == 0


def test_grade_submission_from_references_hits_the_floor():
    sub = {t.task_id: {"source": t.ref_impl, "python_twin": t.ref_python} for t in oa.load_tasks_apple()}
    sub["knowledge"] = {k["id"]: k["answer"] for k in oa.APPLE_KNOWLEDGE}
    rows, know = oa.grade_submission(sub)
    assert len(rows) == 44 and all(r["solved"] for r in rows)
    assert all(r["dataset"] == oa.DATASET_ID and r["split"] == oa.APPLE_SPLIT for r in rows)
    summary = oa.apple_summary(rows, know)
    assert summary["floor"]["ok"] and summary["floor"] == {
        "min_pass": 16, "min_knowledge": 0.8, "tasks_ok": True, "knowledge_ok": True, "ok": True}
    assert summary["tasks"]["n"] == 20 and summary["tasks"]["by_domain"][oa.DOMAIN_ANE] == {"n": 6, "passed": 6}
    assert summary["knowledge"]["score"] == 1.0 and summary["schema"] == oa.SCHEMA_RUN
    # nothing attempted: every row fails with not_attempted, floors fail
    rows, know = oa.grade_submission({})
    assert all(not r["solved"] and r["reason"] == "not_attempted" for r in rows[:20])
    summary = oa.apple_summary(rows, know)
    assert not summary["floor"]["ok"] and not summary["floor"]["tasks_ok"] and not summary["floor"]["knowledge_ok"]
    # a source-only submission (no twin) fails the oracle; a wrong knowledge answer is named
    rows, know = oa.grade_submission({"apl-hld-001": {"source": TASKS["apl-hld-001"].ref_impl},
                                      "knowledge": {"apl-knw-001": "A"}})
    assert rows[0]["reason"] == "oracle: no python twin supplied"
    assert "answered 'A', expected D" in rows[20]["reason"]
    rows, _ = oa.grade_submission({"apl-hld-001": {"source": "x", "python_twin": TASKS["apl-hld-001"].ref_python}},
                                  live_runner=lambda task, src: {"ok": True})
    assert rows[0]["failed_rules"] and rows[0]["oracle_ok"] is True and rows[0]["live_ok"] is True


def test_apple_summary_floor_and_token_accounting():
    rows = [{"task_id": f"apl-hld-{i:03d}", "domain": oa.DOMAIN_ANE if i > 14 else oa.DOMAIN_VULKAN,
             "solved": i <= 15, "total_tokens": 10, "prompt_tokens": 4, "completion_tokens": 6,
             "reasoning_tokens": 0, "wall_s": 1.0, "gen_s": 0.5, "turns": 1, "tokens_estimated": False}
            for i in range(1, 21)]
    s = oa.apple_summary(rows, {"n": 24, "passed": 24, "score": 1.0})
    assert s["tasks"]["passed"] == 15 and s["floor"]["tasks_ok"] is False
    assert s["total_tokens_to_solve"]["total_tokens"] == 200
    s = oa.apple_summary(rows, {"n": 24, "passed": 24, "score": 1.0}, min_pass=15)
    assert s["floor"]["ok"]
    s = oa.apple_summary(rows, {"n": 24, "passed": 19, "score": 19 / 24})
    assert s["floor"]["knowledge_ok"] is False
    assert oa.apple_summary([])["tasks"] == {"n": 0, "passed": 0, "pass_rate": 0.0, "by_domain": {d: {"n": 0, "passed": 0} for d in oa.DOMAINS}}


def test_run_apple_leg_with_fake_chat(tmp_path):
    chat, calls = _fake_chat()
    out = tmp_path / "legs" / "cand.jsonl"
    run = oa.run_apple_leg("http://unused", "cand", out, chat_fn=chat)
    assert len(run["rows"]) == 44 and all(r["solved"] for r in run["rows"])
    assert len(calls) == 21 and "architecture knowledge check" in calls[-1]
    assert run["summary"]["floor"]["ok"] and run["summary"]["endpoint"] == "http://unused"
    assert run["summary"]["tasks_attempted"] == 20
    lines = out.read_text().splitlines()
    assert len(lines) == 44 and json.loads(lines[-1])["task_id"] == "apl-knw-024"
    assert run["summary"]["knowledge_items"][0]["pass"] is True
    # broken twins and wrong knowledge answers fail every row
    chat, _ = _fake_chat(wrong_twin=True, wrong_knowledge=True)
    run = oa.run_apple_leg("http://unused", "cand", tmp_path / "bad.jsonl", chat_fn=chat, max_tokens=99)
    assert not any(r["solved"] for r in run["rows"])
    assert all(r["reason"].startswith("oracle:") for r in run["rows"][:20])
    assert all("expected" in r["reason"] for r in run["rows"][20:])
    assert not run["summary"]["floor"]["ok"]
    # knowledge off -> zeros -> knowledge floor fails; live runner plumbed through
    chat, _ = _fake_chat()
    live = []
    run = oa.run_apple_leg("http://unused", "cand", None, chat_fn=chat, with_knowledge=False,
                           live_runner=lambda task, src: live.append(task.task_id) or {"ok": True})
    assert len(run["rows"]) == 20 and live == [f"apl-hld-{i:03d}" for i in range(1, 21)]
    assert run["rows"][0]["live_ok"] is True and not run["summary"]["floor"]["knowledge_ok"]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cli(*argv):
    return subprocess.run([sys.executable, str(SCRIPT), *argv], capture_output=True, text=True)


def test_cli_verify_list_selfcheck():
    r = _cli("--verify-manifest")
    assert r.returncode == 0
    doc = json.loads(r.stdout)
    assert doc["manifest_sha256"] == oa.APPLE_MANIFEST_SHA256 and doc["tasks"] == 20
    assert doc["disjointness"]["ok"] is True
    r = _cli("--list")
    lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
    assert len(lines) == 44 and lines[0].startswith("apl-hld-001") and lines[-1].startswith("apl-knw-024")
    r = _cli("--selfcheck")
    assert r.returncode == 0 and json.loads(r.stdout)["ok"] is True
    r = _cli()
    assert r.returncode == 2


def test_cli_grade_submission(tmp_path):
    sub = {t.task_id: {"source": t.ref_impl, "python_twin": t.ref_python} for t in oa.load_tasks_apple()}
    sub["knowledge"] = {k["id"]: k["answer"] for k in oa.APPLE_KNOWLEDGE}
    sub_path = tmp_path / "sub.json"
    sub_path.write_text(json.dumps(sub))
    out = tmp_path / "rows.jsonl"
    r = _cli("--grade", str(sub_path), "--out", str(out))
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == {"floor": {"min_pass": 16, "min_knowledge": 0.8, "tasks_ok": True,
                                              "knowledge_ok": True, "ok": True}, "tasks": 20, "of": 20,
                                    "knowledge": 1.0}
    assert len(out.read_text().splitlines()) == 44
    summary = json.loads(out.with_suffix(".summary.json").read_text())
    assert summary["schema"] == oa.SCHEMA_RUN and summary["floor"]["ok"]
    assert summary["seed"] == 0
    empty = tmp_path / "empty.json"
    empty.write_text("{}")
    r = _cli("--grade", str(empty))
    assert r.returncode == 1 and json.loads(r.stdout)["tasks"] == 0
    # an unreachable endpoint fails closed: exit 2, a message, no traceback, no partial receipt
    out = tmp_path / "x.jsonl"
    r = _cli("--endpoint", "http://127.0.0.1:9/v1", "--model", "m", "--out", str(out))
    assert r.returncode == 2 and "optbench_apple_heldout:" in r.stderr and "Traceback" not in r.stderr


def test_parse_apple_reply_empty_source_falls_through():
    """'"source": ""' is not a kernel: isinstance(str) alone accepted it and
    graded a blank file as an extraction success, while the python block after
    the fence went ignored. An empty or whitespace source is absent, exactly
    like an empty twin, and the block fallback still reads it."""
    t1 = TASKS["apl-hld-001"]
    body = "```json\n" + json.dumps({"source": "", "python_twin": t1.ref_python}) + "\n```\n" \
        + "```python\n" + t1.ref_python + "```\n" + "```\n" + t1.ref_impl + "```"
    src, twin, note = oa.parse_apple_reply(body, "mlx")
    # the json fence is metadata; the block fallback then applies its standing
    # rule (first block is the source, the second the twin) — what the empty
    # source must never do is win and grade a blank kernel as extracted
    assert src and src != "" and 'import mlx' not in src[:20]
    assert src == t1.ref_python.strip() and twin == t1.ref_impl.strip()
    assert note == "fallback block parsing"
    # an unfenced object with an empty source falls through the same way
    body = json.dumps({"source": "   "}) + "\n```python\n" + t1.ref_impl + "```"
    src, twin, note = oa.parse_apple_reply(body, "mlx")
    assert src == t1.ref_impl.strip() and note == "fallback block parsing"
    # and a later junk fence does not shadow an earlier good one
    body = "```json\n" + json.dumps({"source": t1.ref_impl, "python_twin": t1.ref_python}) \
        + "\n```\n```json\n{\"notes\": \"scored low\"}\n```"
    src, twin, note = oa.parse_apple_reply(body, "mlx")
    # the junk fence carries no source, so the walk lands on the good one and
    # neither a shadowed source nor a fallback note exists
    assert src == t1.ref_impl.strip() and twin == t1.ref_python.strip() and note is None
