"""Offline tests for selfforge.tensor_xray_diff (pure-NumPy HTTP byte-range diffing).

Every remote test uses an in-memory FakeHub proving:
- Only selected tensor byte ranges are fetched via strict HTTP 206;
- Untouched weight tensors in the same shard are never read;
- HTTP 200 on ranged payload reads is refused before consuming any body byte;
- Coalesced range reads minimize round trips while obeying byte budgets;
- Pure-NumPy codecs, spectral surgery recovery (alpha_hat, R2_proj), BBP spike
  detection, 5-class provenance, and thin-QR LoRA SVD match exact references.
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfforge import tensor_xray as tx
from selfforge import tensor_xray_diff as txd
from tests.test_tensor_xray import FakeHub, FakeResponse, st_header_len


# ---------------------------------------------------------------------------
# Helpers: encode exact NumPy arrays into Safetensors bytes
# ---------------------------------------------------------------------------

def _encode_bf16(arr: np.ndarray) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    u32 = f32.view("<u4")
    # Round-to-nearest-even into upper 16 bits
    u32_r = u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return (u32_r >> np.uint32(16)).astype("<u2").tobytes()


def _st_from_arrays(
    tensors: dict[str, tuple[str, np.ndarray]],
    metadata: dict[str, str] | None = None,
) -> tuple[bytes, dict[str, tuple[int, int]]]:
    """Serialize tensors to safetensors bytes and return (blob, abs_byte_spans)."""
    offset = 0
    table: dict[str, object] = {}
    blobs: list[bytes] = []
    rel_spans: dict[str, tuple[int, int]] = {}
    for name, (dtype, arr) in tensors.items():
        dt = dtype.upper()
        if dt == "BF16":
            raw = _encode_bf16(arr)
        elif dt in ("F8_E4M3", "F8_E5M2"):
            raw = np.ascontiguousarray(arr, dtype=np.uint8).tobytes()
        else:
            raw = np.ascontiguousarray(arr, dtype=txd._NUMPY_DTYPE_MAP[dt]).tobytes()
        nbytes = len(raw)
        table[name] = {
            "dtype": dt,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        rel_spans[name] = (offset, offset + nbytes)
        blobs.append(raw)
        offset += nbytes
    if metadata is not None:
        table["__metadata__"] = metadata
    header = json.dumps(table).encode("utf-8")
    header += b" " * ((-len(header)) % 8)
    payload_start = 8 + len(header)
    abs_spans = {k: (payload_start + a, payload_start + b) for k, (a, b) in rel_spans.items()}
    return struct.pack("<Q", len(header)) + header + b"".join(blobs), abs_spans


@pytest.fixture
def hub():
    return FakeHub()


@pytest.fixture
def client(hub, monkeypatch):
    monkeypatch.setattr(tx, "_OPENER", hub)
    return tx.HubClient(api=hub.api)


# ---------------------------------------------------------------------------
# 1. Pure-NumPy codecs
# ---------------------------------------------------------------------------

def test_pure_numpy_codecs_f64_f32_f16_bf16_fp8_and_scales():
    rng = np.random.default_rng(11)
    vals = rng.normal(0.0, 2.0, size=(8, 12)).astype(np.float32)

    # F64 / F32 / F16 round-trip
    f64 = vals.astype(np.float64) + 1e-12
    np.testing.assert_array_equal(
        txd.decode_tensor_bytes(f64.astype("<f8").tobytes(), "F64", f64.shape, out_dtype=None),
        f64,
    )
    np.testing.assert_array_equal(
        txd.decode_tensor_bytes(vals.astype("<f4").tobytes(), "F32", vals.shape),
        vals,
    )
    f16 = vals.astype("<f2")
    np.testing.assert_array_equal(
        txd.decode_tensor_bytes(f16.tobytes(), "F16", f16.shape, out_dtype=np.float16),
        f16,
    )

    # BF16 bit-exact conversion
    bf16_raw = _encode_bf16(vals)
    bf16_dec = txd.decode_tensor_bytes(bf16_raw, "BF16", vals.shape)
    np.testing.assert_allclose(bf16_dec, vals, rtol=1e-2, atol=1e-2)
    # Exact representable values
    exact = np.array([0.0, -0.0, 1.0, -2.5, 3.75, 256.0], dtype=np.float32)
    np.testing.assert_array_equal(
        txd.decode_bf16_bytes(_encode_bf16(exact), exact.shape), exact
    )

    # FP8 E4M3FN known encodings: 0x38 = 1.0, 0x3C = 1.5, 0x7E = 448.0, 0x7F = NaN, 0x01 = 2^-9
    codes = np.array([[0x00, 0x01, 0x38, 0x3C], [0xB8, 0x7E, 0xFE, 0x7F]], dtype=np.uint8)
    dec_e4 = txd.decode_tensor_bytes(codes.tobytes(), "F8_E4M3", codes.shape)
    np.testing.assert_allclose(dec_e4[0], [0.0, 2.0 ** -9, 1.0, 1.5])
    np.testing.assert_allclose(dec_e4[1, :3], [-1.0, 448.0, -448.0])
    assert np.isnan(dec_e4[1, 3])

    # FP8 E4M3 + UE8M0 2D block scale (exponent 129 -> scale 4.0, 126 -> scale 0.5)
    codes_s = np.full((4, 4), 0x38, dtype=np.uint8)  # all 1.0
    ue8m0 = np.array([[129, 126], [127, 128]], dtype=np.uint8)
    scaled = txd.decode_tensor_bytes(
        codes_s.tobytes(), "F8_E4M3", codes_s.shape, scale=ue8m0, scale_is_ue8m0=True
    )
    expected_scale = np.array([
        [4.0, 4.0, 0.5, 0.5],
        [4.0, 4.0, 0.5, 0.5],
        [1.0, 1.0, 2.0, 2.0],
        [1.0, 1.0, 2.0, 2.0],
    ], dtype=np.float32)
    np.testing.assert_array_equal(scaled, expected_scale)

    # FP8 E5M2 known encodings: 0x3C = 1.0, 0x7B = 57344.0, 0x7C = +inf, 0x7D = NaN
    codes_e5 = np.array([0x00, 0x3C, 0xBC, 0x7B, 0x7C, 0xFC, 0x7D], dtype=np.uint8)
    dec_e5 = txd.decode_tensor_bytes(codes_e5.tobytes(), "F8_E5M2", codes_e5.shape)
    np.testing.assert_allclose(dec_e5[:4], [0.0, 1.0, -1.0, 57344.0])
    assert np.isposinf(dec_e5[4]) and np.isneginf(dec_e5[5]) and np.isnan(dec_e5[6])

    # Truncated buffer refused
    with pytest.raises(tx.FormatError, match="byte length mismatch"):
        txd.decode_tensor_bytes(b"\x00\x01", "F32", (4,))


# ---------------------------------------------------------------------------
# 2. Byte-range exactness, zero untouched reads, coalescing, strict 206
# ---------------------------------------------------------------------------

def test_remote_diff_fetches_only_selected_tensor_ranges_never_untouched(client, hub):
    rng = np.random.default_rng(7)
    huge_untouched = rng.normal(size=(64, 64)).astype(np.float32)  # 16 KiB decoy
    w0 = rng.normal(size=(16, 24)).astype(np.float32)
    w1 = rng.normal(size=(16, 24)).astype(np.float32)

    # Rank-1 edit on w0 only
    u = rng.normal(size=(16, 1)).astype(np.float32)
    v = rng.normal(size=(1, 24)).astype(np.float32)
    w0_b = w0 + 0.25 * (u @ v)

    blob_a, spans_a = _st_from_arrays({
        "model.embed_tokens.weight": ("F32", huge_untouched),
        "model.layers.0.self_attn.o_proj.weight": ("BF16", w0),
        "model.layers.1.mlp.down_proj.weight": ("F32", huge_untouched),
        "model.layers.2.self_attn.o_proj.weight": ("BF16", w1),
    })
    blob_b, spans_b = _st_from_arrays({
        "model.embed_tokens.weight": ("F32", huge_untouched),
        "model.layers.0.self_attn.o_proj.weight": ("BF16", w0_b),
        "model.layers.1.mlp.down_proj.weight": ("F32", huge_untouched),
        "model.layers.2.self_attn.o_proj.weight": ("BF16", w1),
    })
    hub.add_repo("acme/m", "v1", {"model.safetensors": blob_a}, oids={"model.safetensors": "a" * 64})
    hub.add_repo("acme/m", "v2", {"model.safetensors": blob_b}, oids={"model.safetensors": "b" * 64})

    report = txd.cmd_diff_weights(
        client, "acme/m@v1", "acme/m@v2",
        patterns=["*o_proj.weight"],
        coalesce_gap=0,  # prove each untouched tensor span is strictly avoided
    )
    assert [r["name"] for r in report["tensors"]] == [
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.2.self_attn.o_proj.weight",
    ]
    assert report["tensors"][0]["rel_l2_delta"] > 0.05
    assert report["tensors"][1]["byte_identical"] is True
    assert report["tensors"][1]["delta_frob"] == 0.0

    # Verify HTTP ranges never overlapped either untouched huge tensor
    for rev, blob, spans in (("v1", blob_a, spans_a), ("v2", blob_b, spans_b)):
        hlen = 8 + st_header_len(blob)
        untouched_spans = [
            spans["model.embed_tokens.weight"],
            spans["model.layers.1.mlp.down_proj.weight"],
        ]
        rev_ranges = []
        for req in hub.requests:
            if f"/resolve/{rev}/" in req["url"] and req["range"]:
                a, b = (int(p) for p in req["range"].removeprefix("bytes=").split("-"))
                rev_ranges.append((a, b + 1))
        assert (0, 8) in rev_ranges and (8, hlen) in rev_ranges
        for ra, rb in rev_ranges:
            for ua, ub in untouched_spans:
                assert rb <= ua or ra >= ub, f"untouched range [{ua},{ub}) overlapped by [{ra},{rb})"

    assert report["transfer"]["transfer_ratio"] < 0.15


def test_coalescing_merges_adjacent_ranges_and_respects_strict_206(client, hub):
    rng = np.random.default_rng(19)
    tensors = {
        f"model.layers.{i}.self_attn.o_proj.weight": ("F32", rng.normal(size=(8, 8)).astype(np.float32))
        for i in range(4)
    }
    blob, _ = _st_from_arrays(tensors)
    hub.add_repo("acme/c", "v1", {"model.safetensors": blob})
    hub.add_repo("acme/c", "v2", {"model.safetensors": blob})

    # All 4 tensors are contiguous (256 B each = 1024 B total) -> 1 coalesced payload read per side!
    report = txd.cmd_diff_weights(client, "acme/c@v1", "acme/c@v2", max_anchors=4, coalesce_gap=4096)
    assert report["transfer"]["a_chunks"] == 1
    assert report["transfer"]["b_chunks"] == 1
    assert report["provenance"]["verdict"] == "IDENTICAL_MIRROR"

    # Strict 206 refusal on payload fetch (HTTP 200 rejected before consuming body)
    url = client.resolve_url("acme/c", "v1", "model.safetensors")
    hub.overrides[url] = lambda rng_hdr, data: (
        FakeResponse(200, {"Content-Length": str(len(data))}, data, hub, "payload-200")
        if not rng_hdr.startswith("bytes=0-") and not rng_hdr.startswith("bytes=8-")
        else FakeResponse(
            206,
            {
                "Content-Range": f"bytes {rng_hdr.removeprefix('bytes=')}/{len(data)}",
                "Content-Length": str(int(rng_hdr.split("-")[1]) - int(rng_hdr.removeprefix("bytes=").split("-")[0]) + 1),
            },
            data[int(rng_hdr.removeprefix("bytes=").split("-")[0]):int(rng_hdr.split("-")[1]) + 1],
            hub, "hdr-206",
        )
    )
    with pytest.raises(tx.RangeError, match="strict 206 contract"):
        txd.cmd_diff_weights(client, "acme/c@v1", "acme/c@v2", max_anchors=1)
    assert "payload-200" not in hub.body_reads


def test_byte_budget_refused_before_any_payload_range_request(client, hub):
    rng = np.random.default_rng(55)
    w = rng.normal(size=(16, 16)).astype(np.float32)  # 1024 bytes
    blob, _ = _st_from_arrays({
        "model.layers.0.self_attn.o_proj.weight": ("F32", w),
        "model.layers.1.self_attn.o_proj.weight": ("F32", w),
    })
    hub.add_repo("acme/cap", "v1", {"model.safetensors": blob})
    hub.add_repo("acme/cap", "v2", {"model.safetensors": blob})
    hlen = 8 + st_header_len(blob)

    with pytest.raises(tx.RangeError, match="max-total-bytes"):
        txd.cmd_diff_weights(
            client, "acme/cap@v1", "acme/cap@v2",
            patterns=["*o_proj.weight"],
            max_tensor_bytes=2048,
            max_total_bytes=1500,  # 2 * 1024 = 2048 > 1500
        )
    # Only headers were fetched; zero payload bytes requested
    payload_reqs = [
        r for r in hub.requests
        if r["range"] and int(r["range"].split("-")[1]) >= hlen
    ]
    assert payload_reqs == []


def test_row_slice_byte_range_and_fp8_companion_scale(client, hub):
    rng = np.random.default_rng(23)
    codes_a = rng.integers(0x28, 0x48, size=(32, 16), dtype=np.uint8)
    codes_b = codes_a.copy()
    codes_b[:8, :] = np.minimum(codes_b[:8, :] + 1, 0x48)
    scales = np.full((2, 1), 0.25, dtype=np.float32)

    blob_a, _ = _st_from_arrays({
        "model.layers.0.mlp.down_proj.weight": ("F8_E4M3", codes_a),
        "model.layers.0.mlp.down_proj.weight_scale_inv": ("F32", scales),
    })
    blob_b, _ = _st_from_arrays({
        "model.layers.0.mlp.down_proj.weight": ("F8_E4M3", codes_b),
        "model.layers.0.mlp.down_proj.weight_scale_inv": ("F32", scales),
    })
    hub.add_repo("acme/fp8", "v1", {"model.safetensors": blob_a})
    hub.add_repo("acme/fp8", "v2", {"model.safetensors": blob_b})

    report = txd.cmd_diff_weights(client, "acme/fp8@v1", "acme/fp8@v2", max_rows=8)
    row = report["tensors"][0]
    assert row["sliced"] is True
    assert row["original_shape"] == [32, 16]
    assert row["shape"] == [8, 16]
    assert row["bytes_a"] == 8 * 16  # fetched only first 8 rows of FP8 tensor
    assert row["delta_frob"] > 0.0


def test_sharded_index_remote_diff_only_opens_needed_shards(client, hub):
    rng = np.random.default_rng(31)
    w0 = rng.normal(size=(16, 16)).astype(np.float32)
    w1 = rng.normal(size=(16, 16)).astype(np.float32)
    s0_a, _ = _st_from_arrays({"model.layers.0.self_attn.o_proj.weight": ("F32", w0)})
    s1_a, _ = _st_from_arrays({"model.layers.1.self_attn.o_proj.weight": ("F32", w1)})
    s0_b, _ = _st_from_arrays({"model.layers.0.self_attn.o_proj.weight": ("F32", w0 * 1.1)})
    index = json.dumps({
        "weight_map": {
            "model.layers.0.self_attn.o_proj.weight": "model-00001-of-00002.safetensors",
            "model.layers.1.self_attn.o_proj.weight": "model-00002-of-00002.safetensors",
        }
    }).encode("utf-8")

    hub.add_repo("acme/sharded", "v1", {
        "model.safetensors.index.json": index,
        "model-00001-of-00002.safetensors": s0_a,
        "model-00002-of-00002.safetensors": s1_a,
    })
    hub.add_repo("acme/sharded", "v2", {
        "model.safetensors.index.json": index,
        "model-00001-of-00002.safetensors": s0_b,
        "model-00002-of-00002.safetensors": s1_a,
    })

    report = txd.cmd_diff_weights(
        client, "acme/sharded@v1", "acme/sharded@v2", patterns=["*layers.0.*"]
    )
    assert len(report["tensors"]) == 1
    assert abs(report["tensors"][0]["rel_l2_delta"] - 0.1) < 1e-4
    # Shard 2 was never requested at all
    assert not any("model-00002-of-00002.safetensors" in r["url"] for r in hub.requests)


@pytest.mark.parametrize("wmap", [
    {"a.weight": "../../../victim/private/resolve/main/model.safetensors"},
    {"a.weight": "not-in-tree.safetensors"},
    {"a.weight": ["model.safetensors"]},
])
def test_remote_index_shard_must_be_a_string_in_the_tree(client, hub, wmap):
    index = json.dumps({"weight_map": wmap}).encode("utf-8")
    hub.add_repo("acme/evil", "v1", {
        "model.safetensors.index.json": index,
        "model.safetensors": _st_from_arrays({"a.weight": ("F32", np.ones((2, 2), np.float32))})[0],
    })
    hub.add_repo("acme/evil", "v2", {
        "model.safetensors.index.json": index,
        "model.safetensors": _st_from_arrays({"a.weight": ("F32", np.ones((2, 2), np.float32))})[0],
    })
    with pytest.raises((tx.FormatError, tx.HubError)):
        txd.cmd_diff_weights(client, "acme/evil@v1", "acme/evil@v2")
    # No shard payload was ever requested
    assert not any(r["url"].endswith(".safetensors") for r in hub.requests
                   if "index.json" not in r["url"])


def test_remote_index_must_be_a_json_object(client, hub):
    hub.add_repo("acme/listidx", "v1", {
        "model.safetensors.index.json": b"[1,2,3]",
    })
    hub.add_repo("acme/listidx", "v2", {
        "model.safetensors.index.json": b"[1,2,3]",
    })
    with pytest.raises(tx.FormatError):
        txd.cmd_diff_weights(client, "acme/listidx@v1", "acme/listidx@v2")


def test_local_index_shard_must_resolve_inside_root(tmp_path):
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(
        _st_from_arrays({"a.weight": ("F32", np.ones((2, 2), np.float32))})[0]
    )
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a.weight": "../outside.safetensors"}}))
    with pytest.raises(tx.FormatError, match="escapes root"):
        txd.cmd_diff_weights(None, str(ckpt), str(ckpt))


# ---------------------------------------------------------------------------
# 3. Spectral SVD, BBP spike detection, surgery alpha/R2, & 5-class provenance
# ---------------------------------------------------------------------------

def test_svd_spectrum_matches_dense_svd_for_tall_and_wide_matrices():
    rng = np.random.default_rng(42)
    for shape in ((24, 96), (96, 24), (32, 32)):
        mat = rng.normal(size=shape)
        ref_u, ref_s, _ = np.linalg.svd(mat, full_matrices=False)
        summary, u_top = txd.svd_spectrum_summary(mat, n_top=8, return_left_k=4)
        np.testing.assert_allclose(summary["top_svals"], ref_s[:8], rtol=1e-5, atol=1e-5)
        assert abs(summary["frob_norm"] - float(np.linalg.norm(ref_s))) < 1e-5
        # Left singular vectors match up to sign
        for j in range(4):
            assert abs(float(np.dot(u_top[:, j], ref_u[:, j]))) > 1.0 - 1e-10


@pytest.mark.parametrize("alpha,expected_class", [
    (0.5, "PARTIAL_OR_BLENDED_ORTHOGONAL_PROJECTION"),
    (1.0, "EXACT_ORTHOGONAL_PROJECTION"),
    (2.0, "HOUSEHOLDER_REFLECTION_OR_OVERPROJECTION"),
])
def test_surgery_operator_recovers_abliteration_alpha_and_r2(alpha, expected_class):
    rng = np.random.default_rng(101)
    w_base = rng.normal(0.0, 0.05, size=(64, 96))
    u = rng.normal(size=(64,))
    u /= np.linalg.norm(u)
    w_target = w_base - alpha * np.outer(u, u @ w_base)

    delta = txd.compute_tensor_delta(w_base, w_target)
    surg = delta["surgery"]
    assert surg["operator_class"] == expected_class
    assert abs(surg["signal_alpha"] - alpha) < 1e-4
    assert surg["signal_r2_projection"] > 0.9999
    assert delta["svd"]["top1_energy_frac"] > 0.9999
    assert delta["bbp"]["spike_detected"] is True

    prov = txd.classify_delta_provenance([delta])
    assert prov["verdict"] == "SURGICAL_LOW_RANK_EDIT"


def test_provenance_separates_lora_vs_full_rank_vs_wrapper_and_bbp_spike():
    rng = np.random.default_rng(202)
    w_base = rng.normal(0.0, 0.05, size=(80, 96))

    # Additive rank-8 LoRA merge -> LORA_OR_ADAPTER_MERGE
    b = rng.normal(0.0, 0.05, size=(80, 8))
    a = rng.normal(0.0, 0.05, size=(8, 96))
    d_lora = txd.compute_tensor_delta(w_base, w_base + b @ a)
    assert d_lora["surgery"]["operator_class"] == "ADDITIVE_LORA_OR_SFT_UPDATE"
    assert d_lora["surgery"]["signal_r2_projection"] < 0.25
    assert txd.classify_delta_provenance([d_lora])["verdict"] == "LORA_OR_ADAPTER_MERGE"

    # Full-rank training -> FULL_RANK_CONTINUAL_TRAINING (no BBP spike)
    noise = rng.normal(0.0, 0.01, size=(80, 96))
    d_full = txd.compute_tensor_delta(w_base, w_base + noise)
    assert d_full["bbp"]["spike_detected"] is False
    assert txd.classify_delta_provenance([d_full])["verdict"] == "FULL_RANK_CONTINUAL_TRAINING"

    # Subtle rank-1 spike buried inside isotropic quantization noise -> BBP catches spike
    u = rng.normal(size=(80,))
    u /= np.linalg.norm(u)
    v = rng.normal(size=(96,))
    v /= np.linalg.norm(v)
    d_spiked = txd.compute_tensor_delta(w_base, w_base + 0.003 * noise + 0.025 * np.outer(u, v))
    assert d_spiked["bbp"]["spike_detected"] is True

    # Identical weights with changed non-weight sidecar -> WRAPPER_OR_TEMPLATE_ONLY
    d_same = txd.compute_tensor_delta(w_base, w_base)
    assert txd.classify_delta_provenance(
        [d_same], any_weight_shard_changed=False, any_non_weight_changed=True
    )["verdict"] == "WRAPPER_OR_TEMPLATE_ONLY"


# ---------------------------------------------------------------------------
# 4. Exact thin-QR PEFT LoRA SVD + remote/local CLI end-to-end
# ---------------------------------------------------------------------------

def test_thin_qr_lora_svd_matches_dense_svd_and_cli_works(client, hub, tmp_path, capsys):
    rng = np.random.default_rng(77)
    a0 = rng.normal(0.0, 0.1, size=(8, 64)).astype(np.float32)
    b0 = rng.normal(0.0, 0.1, size=(48, 8)).astype(np.float32)
    a1 = rng.normal(0.0, 0.1, size=(4, 64)).astype(np.float32)
    # Rank-1 collapsed adapter on layer 1 to test effective rank detection
    col = rng.normal(size=(48, 1)).astype(np.float32)
    b1 = col @ np.array([[1.0, 0.5, -0.25, 0.0]], dtype=np.float32)

    # Exact mathematical parity vs dense SVD
    scale = 16.0 / 8.0
    got = txd.exact_factored_svd_metrics(b0, a0, scale=scale)
    ref_sv = np.linalg.svd(scale * (b0.astype(np.float64) @ a0.astype(np.float64)), compute_uv=False)
    np.testing.assert_allclose(got["top_singular_values"], ref_sv[:8], rtol=1e-5, atol=1e-5)
    assert abs(got["frobenius_norm"] - float(np.linalg.norm(ref_sv))) < 1e-5
    assert abs(got["spectral_norm"] - float(ref_sv[0])) < 1e-5

    got_r1 = txd.exact_factored_svd_metrics(b1, a1, scale=2.0)
    assert got_r1["top1_energy_share"] > 0.9999
    assert abs(got_r1["effective_shannon_rank"] - 1.0) < 1e-3

    # Remote HF adapter via CLI `lora-svd`
    cfg = {
        "r": 8,
        "lora_alpha": 16,
        "rank_pattern": {"v_proj": 4},
        "alpha_pattern": {"v_proj": 8},
        "use_rslora": True,
    }
    adapter_blob, _ = _st_from_arrays({
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": ("F32", a0),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": ("F32", b0),
        "base_model.model.model.layers.1.self_attn.v_proj.lora_A.weight": ("BF16", a1),
        "base_model.model.model.layers.1.self_attn.v_proj.lora_B.weight": ("BF16", b1),
    })
    hub.add_repo("acme/lora", "main", {
        "adapter_config.json": json.dumps(cfg).encode("utf-8"),
        "adapter_model.safetensors": adapter_blob,
    })

    code = txd.main(["lora-svd", "acme/lora", "--api", hub.api, "--format", "json"])
    assert code == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["schema"] == txd.SCHEMA
    assert rep["summary"]["module_count"] == 2
    assert abs(rep["modules"][0]["scale"] - 16.0 / np.sqrt(8.0)) < 1e-4
    assert abs(rep["modules"][1]["scale"] - 8.0 / np.sqrt(4.0)) < 1e-4
    assert rep["modules"][1]["top1_energy_share"] > 0.999
    assert "lora-svd" in txd.render_lora_svd(rep)

    # Local seek() diff-weights via CLI (zero HTTP calls!)
    fa = tmp_path / "base.safetensors"
    fb = tmp_path / "edited.safetensors"
    w = rng.normal(0.0, 0.05, size=(32, 48)).astype(np.float32)
    u = rng.normal(size=(32,)).astype(np.float32)
    u /= np.linalg.norm(u)
    w_abl = w - np.outer(u, u @ w)
    fa.write_bytes(_st_from_arrays({"model.layers.0.self_attn.o_proj.weight": ("F32", w)})[0])
    fb.write_bytes(_st_from_arrays({"model.layers.0.self_attn.o_proj.weight": ("F32", w_abl)})[0])

    hub.requests.clear()
    code_dw = txd.main(["diff-weights", str(fa), str(fb), "--format", "json"])
    assert code_dw == 0
    assert hub.requests == []
    dw_rep = json.loads(capsys.readouterr().out)
    assert dw_rep["provenance"]["verdict"] == "SURGICAL_LOW_RANK_EDIT"
    assert abs(dw_rep["tensors"][0]["surgery"]["signal_alpha"] - 1.0) < 1e-3
    assert "SURGICAL_LOW_RANK_EDIT" in txd.render_diff_weights(dw_rep)
