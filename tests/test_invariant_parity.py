"""Tests for scripts/invariant_parity.py: the prefill==decode parity gate.

The toy language model below is a one-layer causal-attention LM whose every
reduction is an explicit left fold over a fixed index order, so scoring a
token inside a long prefill or as one decode step performs the same float32
operations in the same order -- the property Invariant-kernel provides on
B200. ``OrderVaryingLM`` folds in a shape-dependent order (the way a tiled
matmul differs between a [T, K] and a [1, K] problem) and must be caught.
"""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import gen5_recipe as gr  # noqa: E402
import gen5_verify as gv  # noqa: E402
import invariant_parity as ip  # noqa: E402

V, D = 16, 8


class FixedOrderLM:
    """Single attention layer + LM head; reductions are sequential folds."""

    split_multirow = False

    def __init__(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        r = lambda *s: torch.randn(*s, generator=g) * 0.5  # noqa: E731
        self.emb, self.wq, self.wk, self.wv = r(V, D), r(D, D), r(D, D), r(D, D)
        self.head = r(D, V)

    def _fold(self, x, w):
        """x [R, K] @ w [K, N], summing k in a fixed order."""
        k = x.shape[1]
        if self.split_multirow and x.shape[0] > 1:  # shape-dependent order
            h = k // 2
            a = self._seq(x[:, :h], w[:h])
            b = self._seq(x[:, h:], w[h:])
            return a + b
        return self._seq(x, w)

    @staticmethod
    def _seq(x, w):
        acc = torch.zeros(x.shape[0], w.shape[1])
        for i in range(x.shape[1]):
            acc = acc + x[:, i:i + 1] * w[i:i + 1]
        return acc

    def _attend(self, h, kc, vc, q_pos0):
        q = self._fold(h, self.wq)
        s = torch.zeros(q.shape[0], kc.shape[0])
        for i in range(D):                         # fixed-order dot over D
            s = s + q[:, i:i + 1] * kc[:, i].unsqueeze(0)
        s = s * (D ** -0.5)
        pos_q = torch.arange(q.shape[0]).unsqueeze(1) + q_pos0
        pos_k = torch.arange(kc.shape[0]).unsqueeze(0)
        s = s.masked_fill(pos_k > pos_q, float("-inf"))
        e = torch.exp(s - s.max(dim=1, keepdim=True).values)
        den = torch.zeros(e.shape[0], 1)
        for j in range(e.shape[1]):                # fixed-order sum over keys
            den = den + e[:, j:j + 1]
        p = e / den
        out = torch.zeros(q.shape[0], D)
        for j in range(p.shape[1]):
            out = out + p[:, j:j + 1] * vc[j:j + 1]
        return out

    def prefill(self, ids):
        h = self.emb[torch.tensor(ids)]
        kc, vc = self._fold(h, self.wk), self._fold(h, self.wv)
        o = self._attend(h, kc, vc, 0)
        return self._fold(h + o, self.head), (kc, vc)

    def decode(self, tok, state):
        kc, vc = state
        h = self.emb[torch.tensor([tok])]
        kc = torch.cat([kc, self._fold(h, self.wk)])
        vc = torch.cat([vc, self._fold(h, self.wv)])
        o = self._attend(h, kc, vc, kc.shape[0] - 1)
        return self._fold(h + o, self.head)[0], (kc, vc)

    def prefill_batch(self, seqs):
        return [self.prefill(s)[0] for s in seqs]

    def engine(self):
        return ip.StepEngine(self.prefill, self.decode, self.prefill_batch)


class OrderVaryingLM(FixedOrderLM):
    split_multirow = True


PROMPT = [3, 1, 4, 1, 5, 9, 2, 6, 5]
GEN = [3, 5, 8, 9, 7, 9]


# ------------------------------------------------------------- bit comparison

def test_ulp_adjacent_floats_and_signed_zero():
    a = torch.tensor([1.0, 0.0, -2.0])
    b = torch.nextafter(a, torch.tensor(float("inf")))
    assert ip.ulp_distance(a, b) == 1.0
    z = ip.compare_bits(torch.tensor([0.0]), torch.tensor([-0.0]))
    assert z["bitwise"] is False and z["max_ulp"] == 0.0  # bits differ, value equal


def test_compare_bits_nan_payload_and_dtype_gate():
    n1 = torch.tensor([float("nan")])
    n2 = torch.tensor([0x7FC00001], dtype=torch.int32).view(torch.float32)
    r = ip.compare_bits(n1, n2)
    assert not r["bitwise"] and r["max_ulp"] == float("inf")
    assert ip.compare_bits(n1, n1.clone())["bitwise"]
    with pytest.raises(TypeError):
        ip.compare_bits(torch.zeros(1), torch.zeros(1, dtype=torch.float64))
    with pytest.raises(ValueError):
        ip.compare_bits(torch.zeros(1), torch.zeros(2))


def test_compare_bits_bf16_first_mismatch():
    a = torch.zeros(2, 3, dtype=torch.bfloat16)
    b = a.clone()
    b[1, 2] = torch.tensor(1.0, dtype=torch.bfloat16)
    r = ip.compare_bits(a, b)
    assert r["first_mismatch"] == [1, 2] and r["n_mismatch"] == 1
    assert r["max_ulp"] > 0


# ---------------------------------------------------------------- the verifier

def test_fixed_order_model_is_prefill_decode_bitwise():
    rec = ip.verify_prefill_decode(FixedOrderLM().engine(), PROMPT, GEN)
    assert rec["bitwise"] is True and rec["max_ulp"] == 0.0
    assert rec["rows"] == len(GEN) and rec["schema"] == ip.SCHEMA


@pytest.mark.parametrize("n_prompt,n_gen", [(1, 1), (2, 2), (7, 5), (33, 9)])
def test_fixed_order_bitwise_across_lengths(n_prompt, n_gen):
    g = torch.Generator().manual_seed(n_prompt * 100 + n_gen)
    prompt = torch.randint(0, V, (n_prompt,), generator=g).tolist()
    gen = torch.randint(0, V, (n_gen,), generator=g).tolist()
    assert ip.verify_prefill_decode(FixedOrderLM(1).engine(), prompt,
                                    gen)["bitwise"]


def test_shape_dependent_order_is_caught():
    """Negative control: a fold whose order depends on the row count differs
    between prefill ([T, K]) and decode ([1, K]); the gate must say so."""
    rec = ip.verify_prefill_decode(OrderVaryingLM().engine(), PROMPT, GEN)
    assert rec["bitwise"] is False
    assert rec["n_mismatch"] > 0 and rec["max_ulp"] >= 1.0
    assert rec["first_mismatch"] is not None


def test_verifier_rejects_empty_inputs_and_short_engine():
    eng = FixedOrderLM().engine()
    with pytest.raises(ValueError, match="non-empty"):
        ip.verify_prefill_decode(eng, [], GEN)

    class Short:
        def score_prefill(self, p, g):
            return torch.zeros(1, V)

        score_decode = score_prefill

    with pytest.raises(ValueError, match="rows"):
        ip.verify_prefill_decode(Short(), PROMPT, GEN)


def test_batch_invariance_pass_fail_and_not_run():
    seqs = [(PROMPT, GEN), (PROMPT[:4], GEN[:3]), (PROMPT[:6], GEN[:2])]
    # batch path differs from the single path only by the order flag
    class Varying(FixedOrderLM):
        def prefill_batch(self, ss):
            m = OrderVaryingLM()
            m.emb, m.wq, m.wk, m.wv, m.head = (self.emb, self.wq, self.wk,
                                               self.wv, self.head)
            return [m.prefill(s)[0] for s in ss]

    ok = ip.verify_batch_invariance(FixedOrderLM().engine(), seqs)
    assert ok["ran"] and ok["bitwise"] and ok["max_ulp"] == 0.0
    bad = ip.verify_batch_invariance(
        ip.StepEngine(Varying().prefill, Varying().decode,
                      Varying().prefill_batch), seqs)
    assert bad["ran"] and not bad["bitwise"]
    nr = ip.verify_batch_invariance(FixedOrderLM().engine(), seqs[:1])
    assert nr["ran"] is False and nr["bitwise"] is False


# ------------------------------------------------------------- RL step wiring

def _step(engine, rollouts_ids, **cfg):
    tasks = gr.fineenvs.load_tasks(
        "FineEnvs/SmolDataEnvs-harbor-train",
        Path(__file__).parent / "fixtures" / "fineenvs"
        / "SmolDataEnvs-harbor-test")
    task = next(t for t in tasks if t["split"] != "heldout")
    rollouts = []
    for i, ids in enumerate(rollouts_ids):
        logits = torch.randn(6, 24)
        rollouts.append(gr.PolicyRollout(
            harness="h", response=f"r{i}", logits=logits,
            train_logits=logits.clone(), labels=torch.randint(0, 24, (6,)),
            prompt_ids=None if ids is None else ids[0],
            gen_ids=None if ids is None else ids[1]))
    config = gr.RecipeConfig(opd_weight=0.0, parity_check=True,
                             parity_engine=engine, **cfg)
    return gr.rl_step(task, rollouts, config)


def test_rl_step_parity_gate_passes_for_fixed_order_engine():
    eng = FixedOrderLM().engine()
    rec = _step(eng, [(PROMPT, GEN), (PROMPT[:5], GEN[:4])])
    assert rec["ok"] is True
    par = rec["prefill_decode_parity"]
    assert par["bitwise"] and par["checked"] == 2 and par["max_ulp"] == 0.0


def test_rl_step_parity_gate_fails_on_shape_dependent_order():
    rec = _step(OrderVaryingLM().engine(), [(PROMPT, GEN), (PROMPT, GEN)])
    assert rec["ok"] is False and "parity failed" in rec["error"]
    assert rec["prefill_decode_parity"]["max_ulp"] >= 1.0


def test_rl_step_parity_gate_refuses_unaudited_and_missing_engine():
    eng = FixedOrderLM().engine()
    rec = _step(eng, [(PROMPT, GEN), None])
    assert rec["ok"] is False and rec["prefill_decode_parity"]["missing_ids"] == 1
    none = _step(None, [(PROMPT, GEN)])
    assert none["ok"] is False and "no parity_engine" in none["error"]


def test_parity_check_is_off_by_default():
    cfg = gr.RecipeConfig()
    assert cfg.parity_check is False and cfg.parity_engine is None


# --------------------------------------------------------------- eval wiring

def _held():
    return [{"schema": "gen5-task/1", "task_id": "h/1", "family": "f",
             "split": "heldout", "prompt": [{"role": "user", "content": "q"}],
             "verifier": {"kind": "harbor", "reward_mode": "exact_short",
                          "answer": "42"}}]


def test_verify_embeds_and_enforces_parity_receipt():
    eng = FixedOrderLM().engine()
    good = ip.verify_prefill_decode(eng, PROMPT, GEN)
    bad = ip.verify_prefill_decode(OrderVaryingLM().engine(), PROMPT, GEN)
    gen = lambda t: "the answer is 42"  # noqa: E731
    assert gv.run_heldout(_held(), gen)["verdict"] == "PASS"
    ok = gv.run_heldout(_held(), gen, parity_receipt=good)
    assert ok["verdict"] == "PASS" and ok["prefill_decode_parity"]["ok"]
    no = gv.run_heldout(_held(), gen, parity_receipt=bad)
    assert no["verdict"] == "FAIL" and "bit-identical" in (
        no["prefill_decode_parity"]["reason"])
    junk = gv.run_heldout(_held(), gen, parity_receipt={"bitwise": True})
    assert junk["verdict"] == "FAIL"


def test_check_parity_receipt_rejects_zero_rows():
    ok, why = ip.check_parity_receipt(
        {"schema": ip.SCHEMA, "bitwise": True, "checked": 0})
    assert not ok and "zero rows" in why
    assert ip.check_parity_receipt(
        {"schema": ip.SCHEMA, "bitwise": True, "checked": 2})[0]


def test_verify_cli_parity_receipt_flag(tmp_path):
    eng = FixedOrderLM().engine()
    good = tmp_path / "parity.json"
    good.write_text(json.dumps(ip.verify_prefill_decode(eng, PROMPT, GEN)))
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(
        ip.verify_prefill_decode(OrderVaryingLM().engine(), PROMPT, GEN)))
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(json.dumps(_held()[0]) + "\n")
    resp = tmp_path / "resp.jsonl"
    resp.write_text(json.dumps({"task_id": "h/1", "response": "42"}) + "\n")
    base = ["--tasks", str(tasks), "--responses", str(resp)]
    assert gv.main(base) == 0
    assert gv.main(base + ["--parity-receipt", str(good)]) == 0
    assert gv.main(base + ["--parity-receipt", str(bad)]) == 1


# ------------------------------------------------- stock HF model, real object

def test_hf_engine_reports_without_claiming_bitwise():
    """A real (random, tiny) HF causal LM goes through the adapter. Stock
    kernels carry no bitwise promise, so assert the receipt is well formed and
    that scoring is self-consistent, not what the answer is."""
    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(
        vocab_size=V, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=64)
    torch.manual_seed(0)
    try:
        model = transformers.LlamaForCausalLM(cfg).eval()
    except ImportError as e:  # transformers 5.x needs torch>=2.6
        pytest.skip(f"transformers cannot build torch models here: {e!s:.60}")
    eng = ip.hf_engine(model)
    rec = ip.verify_prefill_decode(eng, PROMPT, GEN)
    assert rec["rows"] == len(GEN) and rec["dtype"] == "float32"
    assert isinstance(rec["bitwise"], bool)
    # the same call twice is bit-stable (determinism, not parity)
    again = ip.verify_prefill_decode(eng, PROMPT, GEN)
    assert again["bitwise"] == rec["bitwise"] and again["max_ulp"] == rec["max_ulp"]
    # numerically the two paths agree to float tolerance
    pre = eng.score_prefill(PROMPT, GEN)
    dec = eng.score_decode(PROMPT, GEN)
    torch.testing.assert_close(pre, dec, rtol=1e-4, atol=1e-5)


# ----------------------------------------------------------- upstream hand-off

def test_require_sm100_fails_closed_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="needs CUDA"):
        ip.require_sm100()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (8, 6))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "RTX 3090")
    with pytest.raises(RuntimeError, match=r"only B200 \(sm_100\).*RTX 3090"):
        ip.require_sm100()


def test_import_upstream_detects_local_shadow(monkeypatch):
    import invariant_kernel as local  # scripts/invariant_kernel.py

    assert not hasattr(local, "__path__")
    monkeypatch.setitem(sys.modules, "invariant_kernel", local)
    with pytest.raises(ImportError, match="shadowing"):
        ip.import_upstream("transformers")


def test_import_upstream_reports_missing_package(monkeypatch):
    monkeypatch.delitem(sys.modules, "invariant_kernel", raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    with pytest.raises(ImportError, match="B200 only"):
        ip.import_upstream()


def test_upstream_profile_map_does_not_overclaim():
    assert ip.UPSTREAM_PROFILES == {"selfforge-35b": "qwen4_35b"}
    assert "selfforge-9b" not in ip.UPSTREAM_PROFILES


def test_apply_upstream_env_does_not_override(monkeypatch):
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "0")
    assert ip.apply_upstream_env()["VLLM_DISABLE_COMPILE_CACHE"] == "0"
    monkeypatch.delenv("VLLM_DISABLE_COMPILE_CACHE")
    assert ip.apply_upstream_env()["VLLM_DISABLE_COMPILE_CACHE"] == "1"
