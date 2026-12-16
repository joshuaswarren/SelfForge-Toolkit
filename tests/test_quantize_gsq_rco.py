"""Tests for scripts/quantize_gsq_rco.py on synthetic GGUFs.

Run: python3 -m pytest tests/test_quantize_gsq_rco.py
Needs numpy + gguf. The end-to-end test also needs llama-quantize: set
LLAMA_QUANTIZE=/path/to/llama-quantize (and GGUF_PY=/path/to/gguf-py if
the PyPI gguf package lags llama.cpp); it is skipped otherwise.
"""
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
if os.environ.get("GGUF_PY"):
    sys.path.insert(0, os.environ["GGUF_PY"])
gguf = pytest.importorskip("gguf")
import quantize_gsq_rco as q

N_EMBD, N_FF, N_LAYER, N_VOCAB = 256, 512, 2, 512
LLAMA_QUANTIZE = os.environ.get("LLAMA_QUANTIZE") or shutil.which(
    "llama-quantize")


def bf16(x: np.ndarray) -> np.ndarray:
    """float32 -> bf16 bit pattern (round-to-nearest-even) as uint16."""
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def tiny_weights(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    w = {"token_embd.weight": rng.standard_normal((N_VOCAB, N_EMBD)),
         "output_norm.weight": np.ones(N_EMBD),
         "output.weight": rng.standard_normal((N_VOCAB, N_EMBD))}
    for i in range(N_LAYER):
        p = f"blk.{i}."
        w[p + "attn_norm.weight"] = np.ones(N_EMBD)
        for n in ("attn_q", "attn_k", "attn_v", "attn_output"):
            w[p + n + ".weight"] = rng.standard_normal((N_EMBD, N_EMBD))
        w[p + "ffn_norm.weight"] = np.ones(N_EMBD)
        w[p + "ffn_gate.weight"] = rng.standard_normal((N_FF, N_EMBD))
        w[p + "ffn_up.weight"] = rng.standard_normal((N_FF, N_EMBD))
        w[p + "ffn_down.weight"] = rng.standard_normal((N_EMBD, N_FF))
    return {k: (v * 0.02).astype(np.float32) for k, v in w.items()}


def write_bf16_gguf(path: Path, weights: dict, name: str) -> Path:
    """A tiny llama-arch BF16 GGUF; 1-D norms stay F32, as converters do."""
    w = gguf.GGUFWriter(str(path), arch="llama")
    w.add_name(name)
    w.add_context_length(256)
    w.add_embedding_length(N_EMBD)
    w.add_block_count(N_LAYER)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(4)
    w.add_head_count_kv(4)
    w.add_rope_dimension_count(N_EMBD // 4)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_vocab_size(N_VOCAB)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_BF16)
    for k, v in weights.items():
        if v.ndim == 1:
            w.add_tensor(k, v)
        else:
            w.add_tensor(k, bf16(v), raw_shape=v.shape,
                         raw_dtype=gguf.GGMLQuantizationType.BF16)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


# A non-uniform allocation, like an RCO assignment: every matrix gets its
# own type. The test donor is produced with llama-quantize from these.
DONOR_TYPES = {
    "token_embd.weight": "bf16", "output.weight": "q6_k",
    "blk.0.attn_q.weight": "q4_k", "blk.0.attn_k.weight": "q8_0",
    "blk.0.attn_v.weight": "q5_k", "blk.0.attn_output.weight": "q3_k",
    "blk.0.ffn_gate.weight": "q2_k", "blk.0.ffn_up.weight": "q3_k",
    "blk.0.ffn_down.weight": "q4_k",
    "blk.1.attn_q.weight": "q3_k", "blk.1.attn_k.weight": "q4_k",
    "blk.1.attn_v.weight": "q6_k", "blk.1.attn_output.weight": "q4_k",
    "blk.1.ffn_gate.weight": "q3_k", "blk.1.ffn_up.weight": "q2_k",
    "blk.1.ffn_down.weight": "q5_k",
}
TOUCHED = ["blk.0.attn_q.weight", "blk.1.attn_v.weight"]


@pytest.fixture
def models(tmp_path):
    base_w = tiny_weights(0)
    tuned_w = dict(base_w)
    rng = np.random.default_rng(1)
    for n in TOUCHED:  # a LoRA delta on two attention projections
        tuned_w[n] = base_w[n] + 0.01 * rng.standard_normal(
            base_w[n].shape).astype(np.float32)
    return {"base": write_bf16_gguf(tmp_path / "base.gguf", base_w, "base"),
            "merged": write_bf16_gguf(tmp_path / "merged.gguf", tuned_w,
                                      "tuned"),
            "dir": tmp_path}


def f32_of(rt) -> np.ndarray:
    """A BF16 ReaderTensor (raw bytes) as float32 [rows, cols]."""
    return (np.array(rt.data).view(np.uint16).astype(np.uint32)
            << 16).view(np.float32)


def fake_donor(path: Path, src: Path) -> Path:
    """Copy of src with Q8_0 matrices — a donor without llama-quantize.
    Q8_0 is the one K-free type gguf-py can quantize."""
    r = gguf.GGUFReader(str(src))
    w = gguf.GGUFWriter(str(path), arch="llama")
    for f in r.fields.values():
        if f.name == "general.architecture" or f.name.startswith("GGUF."):
            continue
        q._add_field(gguf, w, f)
    for t in r.tensors:
        if t.tensor_type == gguf.GGMLQuantizationType.BF16:
            data = gguf.quants.quantize(f32_of(t),
                                        gguf.GGMLQuantizationType.Q8_0)
            w.add_tensor(t.name, data,
                         raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        else:
            w.add_tensor(t.name, np.array(t.data))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


class TestPlan:
    def test_base_diff_finds_exactly_the_changed_tensors(self, models):
        donor = fake_donor(models["dir"] / "donor.gguf", models["base"])
        plan = q.make_plan(gguf, donor, models["merged"], models["base"], [])
        assert sorted(plan.touched) == sorted(TOUCHED)
        s = plan.summary()
        assert s["touched"] == 2
        assert s["types"]["Q8_0"] == 2 * 7 + 2
        # Q8_0 is 34 bytes per 32 weights: 8.5 bpw on the matrices
        assert s["bpw"] == pytest.approx(8.5)

    def test_regex_marks_touched_without_base(self, models):
        donor = fake_donor(models["dir"] / "donor.gguf", models["base"])
        plan = q.make_plan(gguf, donor, models["merged"], None,
                           [r"attn_q\.weight$"])
        assert plan.touched == ["blk.0.attn_q.weight", "blk.1.attn_q.weight"]

    def test_needs_base_or_regex(self, models):
        donor = fake_donor(models["dir"] / "donor.gguf", models["base"])
        with pytest.raises(SystemExit, match="--base"):
            q.make_plan(gguf, donor, models["merged"], None, [])

    def test_wrong_base_model_is_refused(self, models, tmp_path):
        other = tiny_weights(0)
        other["blk.0.ffn_up.weight"] = other["blk.0.ffn_up.weight"][:256]
        odd = write_bf16_gguf(tmp_path / "odd.gguf", other, "odd")
        donor = fake_donor(tmp_path / "donor.gguf", models["base"])
        with pytest.raises(SystemExit, match="shape mismatch"):
            q.make_plan(gguf, donor, odd, models["base"], [])

    def test_changed_tensor_outside_donor_is_refused(self, models, tmp_path):
        donor_w = tiny_weights(0)
        del donor_w["blk.0.attn_q.weight"]
        donor = write_bf16_gguf(tmp_path / "d.gguf", donor_w, "d")
        with pytest.raises(SystemExit, match="cannot ship"):
            q.make_plan(gguf, donor, models["merged"], models["base"], [])

    def test_type_file_pins_untouched_to_their_own_type(self, models):
        donor = fake_donor(models["dir"] / "donor.gguf", models["base"])
        plan = q.make_plan(gguf, donor, models["merged"], models["base"], [])
        types = {n: i.type_name for n, (i, _) in
                 q.read_tensors(gguf, models["merged"]).items()}
        lines = q.tensor_type_lines(plan, types)
        assert r"^blk\.0\.attn_q\.weight$=q8_0" in lines
        assert r"^blk\.0\.attn_k\.weight$=bf16" in lines
        assert r"^output_norm\.weight$=f32" in lines

    def test_iq2_without_imatrix_is_refused(self, models, tmp_path):
        donor = fake_donor(tmp_path / "donor.gguf", models["base"])
        plan = q.make_plan(gguf, donor, models["merged"], models["base"], [])
        for t in plan.tensors:
            if t["touched"]:
                t["type"] = "IQ2_S"
        with pytest.raises(SystemExit, match="imatrix"):
            q.requantize(plan, models["merged"], {}, "llama-quantize", None,
                         tmp_path, 1)

    def test_imatrix_exempts_embedding_and_output(self, models, tmp_path):
        donor = fake_donor(tmp_path / "donor.gguf", models["base"])
        plan = q.make_plan(gguf, donor, models["merged"], None,
                           [r"^(token_embd|output)\.weight$"])
        for t in plan.tensors:
            if t["touched"]:
                t["type"] = "IQ2_S"
        assert plan.summary()["imatrix_required"] == []

    def test_zero_touched_builds_without_llama_quantize(self, models, tmp_path):
        donor = fake_donor(tmp_path / "donor.gguf", models["base"])
        out = tmp_path / "same.gguf"
        argv = ["build", "--donor", str(donor), "--merged",
                str(models["base"]), "--base", str(models["base"]),
                "--llama-quantize", "/nonexistent/llama-quantize",
                "--out", str(out), "--name", "untouched-pack"]
        if os.environ.get("GGUF_PY"):
            argv += ["--gguf-py", os.environ["GGUF_PY"]]
        assert q.main(argv) == 0
        assert q.verify_pack(gguf, donor, out, os.environ.get("GGUF_PY")) == []

    def test_verify_catches_tampered_untouched_tensor(self, models, tmp_path):
        donor = fake_donor(tmp_path / "donor.gguf", models["base"])
        out = tmp_path / "pack.gguf"
        argv = ["build", "--donor", str(donor), "--merged",
                str(models["base"]), "--base", str(models["base"]),
                "--out", str(out)]
        if os.environ.get("GGUF_PY"):
            argv += ["--gguf-py", os.environ["GGUF_PY"]]
        assert q.main(argv) == 0
        # Flip the final byte of the output file (inside an untouched tensor)
        raw = bytearray(out.read_bytes())
        raw[-1] ^= 0xFF
        out.write_bytes(raw)
        errs = q.verify_pack(gguf, donor, out, os.environ.get("GGUF_PY"))
        assert any("untouched tensor bytes differ" in e for e in errs)


def llama_quantize_donor(src: Path, out: Path, workdir: Path) -> Path:
    import subprocess
    tf = workdir / "donor-types.txt"
    tf.write_text("\n".join(f"^{k.replace('.', chr(92) + '.')}$={v}"
                            for k, v in DONOR_TYPES.items()) + "\n")
    subprocess.run([str(LLAMA_QUANTIZE), "--tensor-type-file", str(tf),
                    str(src), str(out), "Q8_0", "2"], check=True,
                   capture_output=True)
    return out


@pytest.mark.skipif(not LLAMA_QUANTIZE, reason="llama-quantize not found")
class TestBuildEndToEnd:
    def test_build_keeps_donor_bytes_and_requantizes_the_rest(self, models):
        d = models["dir"]
        donor = llama_quantize_donor(models["base"], d / "donor.gguf", d)
        out = d / "pack.gguf"
        argv = ["build", "--donor", str(donor), "--merged",
                str(models["merged"]), "--base", str(models["base"]),
                "--llama-quantize", str(LLAMA_QUANTIZE), "--out", str(out),
                "--name", "SelfForge-test-GSQ-RCO", "--threads", "2"]
        if os.environ.get("GGUF_PY"):
            argv += ["--gguf-py", os.environ["GGUF_PY"]]
        assert q.main(argv) == 0

        got = {t.name: t for t in gguf.GGUFReader(str(out)).tensors}
        don = {t.name: t for t in gguf.GGUFReader(str(donor)).tensors}
        assert {n: don[n].tensor_type.name.lower()
                for n in DONOR_TYPES} == DONOR_TYPES  # non-uniform donor
        assert list(got) == list(don)
        for name, t in don.items():
            assert got[name].tensor_type == t.tensor_type, name
            assert tuple(int(x) for x in got[name].shape) == tuple(
                int(x) for x in t.shape), name
            same = q.tensor_sha(got[name]) == q.tensor_sha(t)
            assert same == (name not in TOUCHED), name
        assert q.verify_pack(gguf, donor, out, os.environ.get("GGUF_PY")) == []
        assert out.stat().st_size == pytest.approx(donor.stat().st_size,
                                                   abs=4096)
        fields = gguf.GGUFReader(str(out)).fields
        assert fields["general.name"].contents() == "SelfForge-test-GSQ-RCO"
        assert fields["selfforge.gsq_rco.requantized"].contents() == \
            ",".join(TOUCHED)

        # the requantized tensor dequantizes back to the tuned weights,
        # not the base weights the donor encoded
        tuned = q.read_tensors(gguf, models["merged"])
        base = q.read_tensors(gguf, models["base"])
        name = "blk.0.attn_q.weight"
        deq = gguf.quants.dequantize(got[name].data, got[name].tensor_type)
        err_tuned = np.abs(deq - f32_of(tuned[name][1])).mean()
        err_base = np.abs(deq - f32_of(base[name][1])).mean()
        assert err_tuned < err_base / 2
