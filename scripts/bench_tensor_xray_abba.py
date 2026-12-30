#!/usr/bin/env python3
"""Matched ABBA CPU + HTTP-Range benchmark for selfforge.tensor_xray."""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import platform
import re
import statistics
import struct
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from selfforge import tensor_xray as tx_after  # noqa: E402


def _load_baseline(path: Path):
    spec = importlib.util.spec_from_file_location("tensor_xray_before", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _gstr(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _build_gguf(
    *,
    n_tokens: int,
    n_merges: int,
    n_scores: int,
    n_tensors: int,
    context_length: int = 32768,
    kept_f32: int = 0,
    kept_strs: int = 0,
) -> tuple[bytes, int]:
    body = bytearray()
    n_kv = 2
    body += _gstr("general.architecture") + struct.pack("<I", 8) + _gstr("qwen4")
    body += _gstr("qwen4.context_length") + struct.pack("<II", 4, context_length)
    if kept_f32 > 0:
        n_kv += 1
        body += _gstr("custom.kept_floats") + struct.pack("<IIQ", 9, 6, kept_f32)
        body += struct.pack("<f", 0.25) * kept_f32
    if kept_strs > 0:
        n_kv += 1
        body += _gstr("custom.kept_tags") + struct.pack("<IIQ", 9, 8, kept_strs)
        body += (struct.pack("<Q", 8) + b"tag_0001") * kept_strs
    if n_tokens > 0:
        n_kv += 1
        body += _gstr("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, n_tokens)
        body += (struct.pack("<Q", 6) + b"tok123") * n_tokens
    if n_merges > 0:
        n_kv += 1
        body += _gstr("tokenizer.ggml.merges") + struct.pack("<IIQ", 9, 8, n_merges)
        body += (struct.pack("<Q", 7) + b"ab cdef") * n_merges
    if n_scores > 0:
        n_kv += 1
        body += _gstr("tokenizer.ggml.scores") + struct.pack("<IIQ", 9, 6, n_scores)
        body += b"\0" * (4 * n_scores)
    for i in range(n_tensors):
        name = f"blk.{i // 8}.attn_{i % 8}.weight"
        body += _gstr(name) + struct.pack("<I2QIQ", 2, 4096, 4096, 12, i * 65536)
    head = b"GGUF" + struct.pack("<IQQ", 3, n_tensors, n_kv)
    data_start = (len(head) + len(body) + 31) // 32 * 32
    raw = head + bytes(body) + b"\0" * (data_start - len(head) - len(body)) + b"\xaa" * 4096
    return raw, data_start


def _st_bytes(tensors: dict[str, tuple[str, list[int]]]) -> bytes:
    offset = 0
    table = {}
    blobs = []
    for name, (dtype, shape) in tensors.items():
        nbytes = tx_after.DTYPE_SIZES[dtype]
        for dim in shape:
            nbytes *= dim
        table[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        blobs.append(b"\0" * nbytes)
        offset += nbytes
    header = json.dumps(table).encode()
    header += b" " * ((-len(header)) % 8)
    return struct.pack("<Q", len(header)) + header + b"".join(blobs)


class _MemResp:
    def __init__(self, status: int, headers: dict[str, str], body: bytes):
        self.status = status
        self.headers = headers
        self._mv = memoryview(body)
        self._pos = 0

    def read(self, n: int = -1) -> bytes:
        if n in (-1, None):
            out = self._mv[self._pos:].tobytes()
            self._pos = len(self._mv)
            return out
        end = min(len(self._mv), self._pos + n)
        out = self._mv[self._pos:end].tobytes()
        self._pos = end
        return out

    def close(self) -> None:
        pass


class _MemHub:
    def __init__(self, api: str = "https://hub.bench"):
        self.api = api
        self.files: dict[tuple[str, str, str], bytes] = {}
        self.trees: dict[tuple[str, str], bytes] = {}

    def add_repo(self, repo: str, rev: str, files: dict[str, bytes], oids: dict[str, str]):
        entries = []
        for path, data in files.items():
            self.files[(repo, rev, path)] = data
            oid = oids.get(path)
            entry = {"type": "file", "path": path, "size": len(data)}
            if oid:
                entry["oid"] = oid
                entry["lfs"] = {"oid": oid, "size": len(data)}
            entries.append(entry)
        self.trees[(repo, rev)] = json.dumps(entries).encode()

    def open(self, request, timeout=None):
        url = request.full_url
        rng = request.headers.get("Range")
        m = re.match(rf"^{re.escape(self.api)}/(?P<repo>[^/]+/[^/]+)/resolve/(?P<rev>[^/]+)/(?P<path>.+)$", url)
        if m:
            data = self.files[(m["repo"], m["rev"], m["path"])]
            if rng is None:
                return _MemResp(200, {"Content-Length": str(len(data))}, data)
            a, b = (int(p) for p in rng.removeprefix("bytes=").split("-"))
            end = min(b, len(data) - 1)
            span = data[a:end + 1]
            return _MemResp(206, {"Content-Range": f"bytes {a}-{end}/{len(data)}",
                                  "Content-Length": str(len(span))}, span)
        m = re.match(rf"^{re.escape(self.api)}/api/models/(?P<repo>[^/]+/[^/]+)/tree/(?P<rev>[^/]+)\?recursive=true$", url)
        if m:
            body = self.trees[(m["repo"], m["rev"])]
            return _MemResp(200, {"Content-Type": "application/json"}, body)
        raise tx_after.urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO(b""))


def _abba(fn_before, fn_after, blocks: int) -> dict:
    fn_before()
    fn_after()
    wall = [[], []]
    cpu = [[], []]
    calls = (fn_before, fn_after)
    for _ in range(blocks):
        for idx in (0, 1, 1, 0):
            w0, c0 = perf_counter_ns(), process_time_ns()
            calls[idx]()
            wall[idx].append((perf_counter_ns() - w0) / 1e6)
            cpu[idx].append((process_time_ns() - c0) / 1e6)
    wb, wa = statistics.median(wall[0]), statistics.median(wall[1])
    cb, ca = statistics.median(cpu[0]), statistics.median(cpu[1])
    return {
        "before_wall_ms": round(wb, 3),
        "after_wall_ms": round(wa, 3),
        "wall_speedup": round(wb / wa, 3),
        "before_cpu_ms": round(cb, 3),
        "after_cpu_ms": round(ca, 3),
        "cpu_speedup": round(cb / ca, 3),
    }


def _gguf_parity(doc_b: dict, doc_a: dict, data_start: int) -> None:
    for key in ("version", "n_kv", "kept", "skipped", "metadata",
                "tensors", "tensor_count", "header_end", "data_start",
                "alignment", "skipped_bytes"):
        assert doc_b[key] == doc_a[key], f"GGUF parity mismatch on {key}"
    assert doc_a["data_start"] == data_start


def _bench_gguf_workload(tx_before, name: str, raw: bytes, data_start: int, blocks: int) -> dict:
    total = len(raw)

    def run(mod):
        r = mod._RangeReader(lambda a, b: (raw[a:b], total), size=total)
        doc = mod.parse_gguf(r, lambda k: k not in mod._GGUF_VOCAB_KEYS)
        assert r.max_end <= data_start, f"payload byte read: {r.max_end} > {data_start}"
        return doc, r.requests, r.fetched

    doc_b, req_b, bytes_b = run(tx_before)
    doc_a, req_a, bytes_a = run(tx_after)
    _gguf_parity(doc_b, doc_a, data_start)
    timing = _abba(lambda: run(tx_before), lambda: run(tx_after), blocks)
    return {
        "workload": name,
        "header_bytes": data_start,
        "before_range_requests": req_b,
        "after_range_requests": req_a,
        "range_request_reduction": round(req_b / req_a, 2),
        "before_bytes_fetched": bytes_b,
        "after_bytes_fetched": bytes_a,
        "exact_parity": True,
        **timing,
    }


def _bench_gguf_diff(tx_before, blocks: int) -> dict:
    raw_a, end_a = _build_gguf(n_tokens=151936, n_merges=151387, n_scores=151936,
                               n_tensors=512, context_length=32768)
    raw_b, end_b = _build_gguf(n_tokens=151936, n_merges=151387, n_scores=151936,
                               n_tensors=512, context_length=131072)
    hub = _MemHub()
    hub.add_repo("acme/qwen4", "v1", {"model.gguf": raw_a}, {"model.gguf": "11" * 32})
    hub.add_repo("acme/qwen4", "v2", {"model.gguf": raw_b}, {"model.gguf": "22" * 32})

    def run(mod):
        old_opener = mod._OPENER
        mod._OPENER = hub
        try:
            client = mod.HubClient(api=hub.api)
            rep = mod.cmd_diff(client, "acme/qwen4", "v1", "acme/qwen4", "v2", file="model.gguf")
            assert client.max_range_end <= max(end_a, end_b)
            return rep
        finally:
            mod._OPENER = old_opener

    rep_b, rep_a = run(tx_before), run(tx_after)
    assert rep_b["gguf"] == rep_a["gguf"]
    timing = _abba(lambda: run(tx_before), lambda: run(tx_after), blocks)
    req_b = rep_b["http"]["range_requests"]
    req_a = rep_a["http"]["range_requests"]
    return {
        "workload": "gguf_qwen4_151k_diff",
        "header_bytes": end_a,
        "before_range_requests": req_b,
        "after_range_requests": req_a,
        "range_request_reduction": round(req_b / req_a, 2),
        "before_bytes_fetched": rep_b["http"]["bytes_fetched"],
        "after_bytes_fetched": rep_a["http"]["bytes_fetched"],
        "exact_parity": True,
        **timing,
    }


def _bench_sharded_diff(tx_before, blocks: int) -> dict:
    n_shards = 16
    hub = _MemHub()
    for rev, changed in (("v1", None), ("v2", 7)):
        files, oids, wmap = {}, {}, {}
        for i in range(1, n_shards + 1):
            shard = f"model-{i:05d}-of-{n_shards:05d}.safetensors"
            tensors = {}
            for k in range(32):
                tname = f"model.layers.{i}.proj_{k}.weight"
                shape = [64, 128] if (changed == i and k == 0) else [64, 64]
                tensors[tname] = ("BF16", shape)
                wmap[tname] = shard
            files[shard] = _st_bytes(tensors)
            oids[shard] = f"{'ff' if changed == i else 'aa'}{i:062d}"
        files["model.safetensors.index.json"] = json.dumps({"weight_map": wmap}).encode()
        oids["model.safetensors.index.json"] = "99" * 32 if changed else "88" * 32
        hub.add_repo("acme/qwen4-35b", rev, files, oids)

    shards = [f"model-{i:05d}-of-{n_shards:05d}.safetensors" for i in range(1, n_shards + 1)]

    def run_naive_all_shards():
        old_opener = tx_before._OPENER
        tx_before._OPENER = hub
        try:
            client = tx_before.HubClient(api=hub.api)
            diffs = {}
            for shard in shards:
                ha = tx_before.fetch_safetensors(client, "acme/qwen4-35b", "v1", shard)
                hb = tx_before.fetch_safetensors(client, "acme/qwen4-35b", "v2", shard)
                hd = tx_before._diff_st_headers(ha, hb)
                if not hd["headers_equal"]:
                    diffs[shard] = hd
            return diffs, client.receipt()
        finally:
            tx_before._OPENER = old_opener

    def run_oid_skipping():
        old_opener = tx_after._OPENER
        tx_after._OPENER = hub
        try:
            client = tx_after.HubClient(api=hub.api)
            rep = tx_after.cmd_diff(client, "acme/qwen4-35b", "v1", "acme/qwen4-35b", "v2")
            return rep["sharded_safetensors"], client.receipt()
        finally:
            tx_after._OPENER = old_opener

    diffs_b, http_b = run_naive_all_shards()
    sharded_a, http_a = run_oid_skipping()
    assert list(diffs_b.keys()) == sharded_a["shards_inspected"] == ["model-00007-of-00016.safetensors"]
    assert diffs_b["model-00007-of-00016.safetensors"] == (
        sharded_a["shard_header_diffs"]["model-00007-of-00016.safetensors"]["header_diff"]
    )
    timing = _abba(run_naive_all_shards, run_oid_skipping, blocks)
    return {
        "workload": "sharded_16_diff_1_changed",
        "shards_total": n_shards,
        "shards_skipped_unchanged": len(sharded_a["shards_skipped_unchanged"]),
        "before_range_requests": http_b["range_requests"],
        "after_range_requests": http_a["range_requests"],
        "range_request_reduction": round(http_b["range_requests"] / http_a["range_requests"], 2),
        "before_bytes_fetched": http_b["bytes_fetched"],
        "after_bytes_fetched": http_a["bytes_fetched"],
        "exact_parity": True,
        **timing,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True,
                    help="Baseline selfforge/tensor_xray.py from PR base commit")
    ap.add_argument("--blocks", type=int, default=5,
                    help="ABBA blocks (2 samples per arm per block)")
    args = ap.parse_args(argv)
    tx_before = _load_baseline(args.baseline)

    raw_llama3, end_llama3 = _build_gguf(
        n_tokens=128256, n_merges=280147, n_scores=128256, n_tensors=291,
    )
    raw_qwen4, end_qwen4 = _build_gguf(
        n_tokens=151936, n_merges=151387, n_scores=151936, n_tensors=512,
    )
    raw_kept, end_kept = _build_gguf(
        n_tokens=0, n_merges=0, n_scores=0, n_tensors=1000,
        kept_f32=32768, kept_strs=16384,
    )

    rows = [
        _bench_gguf_workload(tx_before, "gguf_llama3_128k_vocab", raw_llama3, end_llama3, args.blocks),
        _bench_gguf_workload(tx_before, "gguf_qwen4_151k_vocab", raw_qwen4, end_qwen4, args.blocks),
        _bench_gguf_workload(tx_before, "gguf_kept_arrays_1k_tensors", raw_kept, end_kept, args.blocks),
        _bench_gguf_diff(tx_before, args.blocks),
        _bench_sharded_diff(tx_before, args.blocks),
    ]
    print(json.dumps({
        "scope": "selfforge.tensor_xray fast GGUF byte-range engine + OID-skipping sharded safetensors diff",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "order": "ABBA",
        "blocks": args.blocks,
        "samples_per_arm": 2 * args.blocks,
        "workloads": rows,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
