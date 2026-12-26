"""Bit-exact parity, sharded streaming, and ABBA benchmark tests for
scripts/adapter_soup_lab.py fused kernels and scripts/streaming_checkpoint_soup.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import adapter_soup_lab as lab  # noqa: E402
import bench_streaming_soup as bench  # noqa: E402
import streaming_checkpoint_soup as stream_soup  # noqa: E402


def _make_sd(seed: int, dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "model.layers.3.self_attn.q_proj.weight": (torch.randn(16, 16, generator=g) * 0.2).to(dtype=dtype),
        "model.layers.3.self_attn.v_proj.weight": (torch.randn(16, 16, generator=g) * 0.2).to(dtype=dtype),
        "model.layers.2.linear_attn.q_proj.weight": (torch.randn(16, 16, generator=g) * 0.2).to(dtype=dtype),
        "model.layers.7.mlp.experts.0.up_proj.weight": (torch.randn(16, 16, generator=g) * 0.2).to(dtype=dtype),
        "model.embed_tokens.weight": (torch.randn(24, 16, generator=g) * 0.2).to(dtype=dtype),
        "ple_hash_primes": torch.tensor([1000003, 1000033, 1000037], dtype=torch.int64),
    }


def _write_sharded_checkpoint(
    sd: dict[str, torch.Tensor],
    out_dir: Path,
    shard_groups: list[list[str]],
    *,
    include_support: bool = False,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    weight_map: dict[str, str] = {}
    n_shards = len(shard_groups)
    for i, keys in enumerate(shard_groups):
        sname = f"model-{i + 1:05d}-of-{n_shards:05d}.safetensors"
        save_file({k: sd[k] for k in keys}, str(out_dir / sname), metadata={"format": "pt"})
        for k in keys:
            weight_map[k] = sname
    (out_dir / stream_soup.INDEX_FILENAME).write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2), encoding="utf-8",
    )
    if include_support:
        (out_dir / "config.json").write_text(json.dumps({"model_type": "qwen4"}), encoding="utf-8")
        (out_dir / "tokenizer.json").write_text(json.dumps({"version": "1.0"}), encoding="utf-8")
    return out_dir


def _load_sharded_checkpoint(ckpt_dir: Path) -> dict[str, torch.Tensor]:
    idx_path = ckpt_dir / stream_soup.INDEX_FILENAME
    if idx_path.is_file():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        out: dict[str, torch.Tensor] = {}
        for sname in sorted(set(idx["weight_map"].values())):
            out.update(load_file(str(ckpt_dir / sname)))
        return out
    st_files = sorted(ckpt_dir.glob("*.safetensors"))
    assert len(st_files) == 1
    return load_file(str(st_files[0]))


# ---------------------------------------------------------------------------
# 1. Exact O(N) quantile & fused in-place kernel parity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [3, 4, 15, 16, 100, 1025])
@pytest.mark.parametrize("q", [0.0, 0.02, 0.20, 0.50, 0.98, 1.0])
def test_exact_quantile_1d_matches_torch_quantile(n, q):
    g = torch.Generator().manual_seed(n * 17)
    x = torch.randn(n, dtype=torch.float64, generator=g).abs()
    # Inject duplicates & extreme outlier spikes
    if n >= 4:
        x[1] = x[0]
        x[-1] = 1e5
    got = lab._exact_quantile_1d(x, q)
    want = float(torch.quantile(x, q).item())
    assert got == pytest.approx(want, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("density", [0.20, 0.35, 1.0])
def test_fused_merge_ties_bit_exact_with_reference(dtype, density):
    sds = [_make_sd(1, dtype), _make_sd(2, dtype), _make_sd(3, dtype)]
    weights = [0.60, 0.25, 0.15]
    # Without base_sd (LoRA delta space)
    ref = bench.ref_merge_ties(sds, weights, density=density, base_sd=None, scale=1.0)
    got, _ = lab.merge_ties(sds, weights, density=density, base_sd=None, scale=1.0)
    for k in ref:
        assert torch.equal(got[k], ref[k]), f"mismatch on {k} ({dtype}, d={density})"

    # With base_sd = sds[0] (dense task-vector mode)
    ref_b = bench.ref_merge_ties(sds, weights, density=density, base_sd=sds[0], scale=0.4)
    got_b, _ = lab.merge_ties(sds, weights, density=density, base_sd=sds[0], scale=0.4)
    for k in ref_b:
        assert torch.equal(got_b[k], ref_b[k]), f"base mismatch on {k} ({dtype}, d={density})"


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16])
def test_fused_dare_ties_and_breadcrumbs_match_reference_bit_exact(dtype):
    sds = [_make_sd(11, dtype), _make_sd(12, dtype), _make_sd(13, dtype)]
    weights = [0.70, 0.15, 0.15]

    ref_dare = bench.ref_merge_dare_ties_fp64(
        sds, weights, drop_rate=0.50, density=0.40, base_sd=sds[0], seed=77, scale=0.3,
    )
    got_dare, _ = lab.merge_dare_ties(
        sds, weights, drop_rate=0.50, density=0.40, base_sd=sds[0], seed=77, scale=0.3,
    )
    for k in ref_dare:
        assert torch.equal(got_dare[k], ref_dare[k]), f"dare mismatch on {k} ({dtype})"

    ref_bc = bench.ref_merge_breadcrumbs(sds[0], sds[1], alpha=0.25, beta=0.20, gamma=0.05)
    got_bc, _ = lab.merge_breadcrumbs(sds[0], sds[1], alpha=0.25, beta=0.20, gamma=0.05)
    for k in ref_bc:
        assert torch.equal(got_bc[k], ref_bc[k]), f"breadcrumbs mismatch on {k} ({dtype})"


def test_inplace_slerp_matches_unit_vector_formula():
    sft = _make_sd(21, torch.float32)
    rl = _make_sd(22, torch.float32)
    got, info = lab.merge_slerp(sft, rl, t=0.35)
    assert info["merged_keys"] == 5
    for k in sft:
        if not sft[k].is_floating_point():
            assert torch.equal(got[k], sft[k])
            continue
        v0 = sft[k].to(torch.float64)
        v1 = rl[k].to(torch.float64)
        n0, n1 = torch.linalg.norm(v0), torch.linalg.norm(v1)
        u0, u1 = v0 / n0, v1 / n1
        dot = float((u0 * u1).sum().clamp(-1.0, 1.0).item())
        omega = float(torch.acos(torch.tensor(dot, dtype=torch.float64)).item())
        sin_o = float(torch.sin(torch.tensor(omega, dtype=torch.float64)).item())
        c0 = float(torch.sin(torch.tensor(0.65 * omega, dtype=torch.float64)).item()) / sin_o
        c1 = float(torch.sin(torch.tensor(0.35 * omega, dtype=torch.float64)).item()) / sin_o
        want = ((c0 * u0 + c1 * u1) * (0.65 * n0 + 0.35 * n1)).to(dtype=sft[k].dtype)
        torch.testing.assert_close(got[k], want, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. Multi-shard streaming checkpoint souping bit-exact parity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", stream_soup.SUPPORTED_METHODS)
def test_stream_soup_checkpoints_bit_exact_across_all_methods(tmp_path, method):
    sd0 = _make_sd(31, torch.bfloat16)
    sd1 = _make_sd(32, torch.bfloat16)
    sd2 = _make_sd(33, torch.bfloat16)

    keys = list(sd0.keys())
    # Deliberately misalign shard layouts across checkpoints to prove key->shard lookup works
    layout0 = [keys[:2], keys[2:4], keys[4:]]
    layout1 = [keys[3:], keys[:3]]
    layout2 = [keys[1::2], keys[0::2]]

    c0 = _write_sharded_checkpoint(sd0, tmp_path / "c0", layout0, include_support=True)
    c1 = _write_sharded_checkpoint(sd1, tmp_path / "c1", layout1)
    c2 = _write_sharded_checkpoint(sd2, tmp_path / "c2", layout2)

    out_dir = tmp_path / f"out_{method}"
    if method in ("breadcrumbs", "slerp", "layer_typed"):
        ckpts = [c0, c1]
        weights = None
        base_path = None
    else:
        ckpts = [c0, c1, c2]
        weights = [0.6, 0.2, 0.2]
        base_path = c0 if method != "linear" else None

    receipt = stream_soup.stream_soup_checkpoints(
        ckpts,
        out_dir,
        method=method,
        weights=weights,
        base_path=base_path,
        density=0.35,
        drop_rate=0.50,
        beta=0.20,
        gamma=0.05,
        alpha=0.25,
        slerp_t=0.30,
        scale=0.40,
        seed=99,
        layer_indices=lab.QWEN4_FULL_ATTN_LAYERS,
        use_ties_trim=True,
        ties_density=0.40,
        max_open_shards=2,
    )

    # Compare tensor-for-tensor against in-memory adapter_soup_lab
    if method == "linear":
        want, _ = lab.merge_linear([sd0, sd1, sd2], [0.6, 0.2, 0.2], layer_indices=lab.QWEN4_FULL_ATTN_LAYERS)
    elif method == "ties":
        want, _ = lab.merge_ties(
            [sd0, sd1, sd2], [0.6, 0.2, 0.2], density=0.35, base_sd=sd0,
            layer_indices=lab.QWEN4_FULL_ATTN_LAYERS, scale=0.40,
        )
    elif method == "dare_ties":
        want, _ = lab.merge_dare_ties(
            [sd0, sd1, sd2], [0.6, 0.2, 0.2], drop_rate=0.50, density=0.35, base_sd=sd0,
            layer_indices=lab.QWEN4_FULL_ATTN_LAYERS, seed=99, scale=0.40,
        )
    elif method == "breadcrumbs":
        want, _ = lab.merge_breadcrumbs(
            sd0, sd1, alpha=0.25, beta=0.20, gamma=0.05, layer_indices=lab.QWEN4_FULL_ATTN_LAYERS,
        )
    elif method == "breadcrumbs_ties":
        want, _ = lab.merge_breadcrumbs_ties(
            [sd0, sd1, sd2], [0.6, 0.2, 0.2], density=0.35, beta=0.20, gamma=0.05, base_sd=sd0,
            layer_indices=lab.QWEN4_FULL_ATTN_LAYERS, scale=0.40,
        )
    elif method == "slerp":
        want, _ = lab.merge_slerp(sd0, sd1, t=0.30, layer_indices=lab.QWEN4_FULL_ATTN_LAYERS)
    elif method == "layer_typed":
        want, _ = lab.merge_layer_typed(
            sd0, sd1, layer_indices=lab.QWEN4_FULL_ATTN_LAYERS, use_ties_trim=True, ties_density=0.40,
        )
    else:
        raise AssertionError(method)

    got = _load_sharded_checkpoint(out_dir)
    assert set(got.keys()) == set(want.keys())
    for k in want:
        assert torch.equal(got[k], want[k]), f"stream mismatch on method={method} key={k}"

    # Support files, shard index, integer tensors, and receipt preserved
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "tokenizer.json").is_file()
    assert (out_dir / stream_soup.INDEX_FILENAME).is_file()
    assert (out_dir / stream_soup.RECEIPT_FILENAME).is_file()
    assert receipt["shards"] == len(layout0)
    assert torch.equal(got["ple_hash_primes"], sd0["ple_hash_primes"])


def test_stream_soup_single_file_and_fail_closed_guards(tmp_path):
    sd0 = _make_sd(41, torch.float32)
    sd1 = _make_sd(42, torch.float32)
    f0 = tmp_path / "a.safetensors"
    f1 = tmp_path / "b.safetensors"
    save_file(sd0, str(f0))
    save_file(sd1, str(f1))

    out_dir = tmp_path / "single_out"
    receipt = stream_soup.stream_soup_checkpoints([f0, f1], out_dir, method="ties", weights=[0.8, 0.2], density=0.5)
    assert receipt["shards"] == 1
    got = _load_sharded_checkpoint(out_dir)
    want, _ = lab.merge_ties([sd0, sd1], [0.8, 0.2], density=0.5)
    for k in want:
        assert torch.equal(got[k], want[k])

    # Refuses to overwrite non-empty destination
    with pytest.raises(ValueError, match="new or empty"):
        stream_soup.stream_soup_checkpoints([f0, f1], out_dir, method="ties")

    # Refuses mismatched integer buffers
    sd1_bad = dict(sd1)
    sd1_bad["ple_hash_primes"] = sd1["ple_hash_primes"] + 1
    f1_bad = tmp_path / "b_bad.safetensors"
    save_file(sd1_bad, str(f1_bad))
    with pytest.raises(ValueError, match="non-float tensor differs"):
        stream_soup.stream_soup_checkpoints([f0, f1_bad], tmp_path / "bad_out", method="ties")


def test_stream_soup_cli_and_abba_benchmark_smoke(tmp_path):
    sd0 = _make_sd(51, torch.bfloat16)
    sd1 = _make_sd(52, torch.bfloat16)
    keys = list(sd0.keys())
    c0 = _write_sharded_checkpoint(sd0, tmp_path / "cli_c0", [keys[:3], keys[3:]], include_support=True)
    c1 = _write_sharded_checkpoint(sd1, tmp_path / "cli_c1", [keys[:3], keys[3:]])
    out_dir = tmp_path / "cli_out"

    rc = stream_soup.main([
        "--checkpoints", str(c0), str(c1),
        "--weights", "0.8", "0.2",
        "--method", "ties",
        "--base", str(c0),
        "--full-attn-only",
        "--out", str(out_dir),
    ])
    assert rc == 0
    assert (out_dir / stream_soup.RECEIPT_FILENAME).is_file()

    report = bench.run_benchmark(n_ckpts=3, n_shards=3, tensors_per_shard=2, dim=64, rounds=1)
    assert report["all_bit_exact"] is True
    assert report["ties_in_memory"]["wall_speedup_x"] > 0.0
    assert report["sharded_disk_ties"]["bit_exact"] is True
