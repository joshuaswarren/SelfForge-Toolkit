"""Offline tests for selfforge.tensor_xray.

Every HTTP interaction runs against a FakeHub that serves tiny generated
safetensors/GGUF/JSON fixtures from memory and records each request. The
tests prove the module's contract byte-for-byte: exact Range spans, zero
weight-payload bytes ever requested, a rejected 200 whose body is never
read and never retried, and auth that never crosses hosts on redirects.
No test performs network I/O.
"""
import io
import json
import re
import struct
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfforge import tensor_xray as tx  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
API = "https://hub.test"
GGUF_STR, GGUF_ARR, GGUF_U32 = 8, 9, 4


# ---------------------------------------------------------------------------
# fixtures: hand-built bytes
# ---------------------------------------------------------------------------

def st_bytes(tensors, metadata=None, payload_pad=0):
    """Hand-write safetensors bytes: u64 header len, aligned JSON, payload."""
    offset = 0
    table = {}
    blobs = []
    for name, (dtype, shape) in tensors.items():
        nbytes = tx.DTYPE_SIZES[dtype]
        for d in shape:
            nbytes *= d
        table[name] = {"dtype": dtype, "shape": list(shape),
                       "data_offsets": [offset, offset + nbytes]}
        blobs.append(bytes((offset + i) % 251 for i in range(nbytes)))
        offset += nbytes
    if metadata is not None:
        table["__metadata__"] = metadata
    header = json.dumps(table).encode()
    header += b" " * ((-len(header)) % 8)
    return struct.pack("<Q", len(header)) + header + b"".join(blobs) \
        + b"\0" * payload_pad


def _gstr(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def gguf_bytes(version, kvs, tensors, payload=b"", align=32):
    """Build a GGUF file; also return string-content spans for skip proofs.

    kvs: [(key, kind, value)] with kind in {"str", "u32", "arr_str"};
    tensors: [(name, dims, type_id, offset)].
    """
    layout = {}
    body = bytearray()

    def spans_add(key, start, raw):
        layout.setdefault(key, []).append((start, start + len(raw)))

    for key, kind, value in kvs:
        body += _gstr(key)
        if kind == "str":
            body += struct.pack("<I", GGUF_STR)
            raw = value.encode()
            spans_add(key, 24 + len(body) + 8, raw)
            body += _gstr(value)
        elif kind == "u32":
            body += struct.pack("<I", GGUF_U32) + struct.pack("<I", value)
        elif kind == "arr_str":
            body += struct.pack("<I", GGUF_ARR) + struct.pack("<I", GGUF_STR)
            body += struct.pack("<Q", len(value))
            for item in value:
                raw = item.encode()
                spans_add(key, 24 + len(body) + 8, raw)
                body += _gstr(item)
        else:
            raise ValueError(kind)
    for name, dims, ttype, off in tensors:
        body += _gstr(name)
        body += struct.pack("<I", len(dims))
        body += struct.pack(f"<{len(dims)}Q", *dims)
        body += struct.pack("<I", ttype) + struct.pack("<Q", off)
    head = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(kvs))
    data_start = (len(head) + len(body) + align - 1) // align * align
    raw = head + bytes(body) + b"\0" * (data_start - len(head) - len(body)) \
        + payload
    assert len(raw) == data_start + len(payload)
    return raw, layout, data_start


def st_header_len(raw):
    return struct.unpack("<Q", raw[:8])[0]


# ---------------------------------------------------------------------------
# fake HTTP layer
# ---------------------------------------------------------------------------

class FakeResponse:
    def __init__(self, status, headers, body, hub=None, tag=None):
        self.status = status
        self.headers = headers
        self._body = body
        self._hub = hub
        self._tag = tag or f"resp-{id(self)}"

    def read(self, n=-1):
        if self._hub is not None:
            self._hub.body_reads.append(self._tag)
        take = len(self._body) if n in (-1, None) else n
        chunk, self._body = self._body[:take], self._body[take:]
        return chunk

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeHub:
    """In-memory Hub: resolve (200 full / 206 ranged), tree JSON, redirects."""

    def __init__(self, api=API):
        self.api = api
        self.files = {}       # (repo, rev, path) -> bytes
        self.trees = {}       # (repo, rev) -> [entry]
        self.exact = {}       # url -> bytes (CDN stands-ins)
        self.redirects = {}   # url -> Location
        self.overrides = {}   # url -> callable(rng, data) -> FakeResponse
        self.requests = []    # {url, range, auth}
        self.body_reads = []  # tags of responses whose body was read

    def add_repo(self, repo, rev, files, oids=None):
        entries = self.trees.setdefault((repo, rev), [])
        for path, data in files.items():
            self.files[(repo, rev, path)] = data
            oid = (oids or {}).get(path)
            entry = {"type": "file", "path": path, "size": len(data)}
            if oid:
                entry["oid"] = oid
                entry["lfs"] = {"oid": oid, "size": len(data)}
            entries.append(entry)

    # opener interface used by HubClient via tx._OPENER
    def open(self, request, timeout=None):
        url = request.full_url
        rng = request.headers.get("Range")
        auth = request.headers.get("Authorization")
        self.requests.append({"url": url, "range": rng, "auth": auth})
        if url in self.redirects:
            raise tx.urllib.error.HTTPError(
                url, 302, "Found", {"Location": self.redirects[url]},
                io.BytesIO(b""))
        if url in self.exact:
            return self._serve(url, rng, self.exact[url])
        m = re.match(rf"^{re.escape(self.api)}/(?P<repo>[^/]+/[^/]+)"
                     rf"/resolve/(?P<rev>[^/]+)/(?P<path>.+)$", url)
        if m:
            key = (m["repo"], m["rev"], m["path"])
            if key not in self.files:
                raise tx.urllib.error.HTTPError(
                    url, 404, "Not Found", {}, io.BytesIO(b""))
            return self._serve(url, rng, self.files[key])
        m = re.match(rf"^{re.escape(self.api)}/api/models/(?P<repo>[^/]+/[^/]+)"
                     rf"/tree/(?P<rev>[^/]+)\?recursive=true$", url)
        if m:
            doc = self.trees.get((m["repo"], m["rev"]), [])
            return FakeResponse(200, {"Content-Type": "application/json"},
                                json.dumps(doc).encode(), self, f"tree:{url}")
        raise tx.urllib.error.HTTPError(url, 404, "Not Found", {},
                                        io.BytesIO(b""))

    def _serve(self, url, rng, data):
        if rng is None:
            return FakeResponse(200, {"Content-Length": str(len(data))},
                                data, self, f"full:{url}")
        if url in self.overrides:
            return self.overrides[url](rng, data)
        a, b = (int(part) for part in rng.removeprefix("bytes=").split("-"))
        if a >= len(data):
            raise tx.urllib.error.HTTPError(
                url, 416, "Range Not Satisfiable",
                {"Content-Range": f"bytes */{len(data)}"}, io.BytesIO(b""))
        end = min(b, len(data) - 1)
        span = data[a:end + 1]
        return FakeResponse(206, {
            "Content-Range": f"bytes {a}-{end}/{len(data)}",
            "Content-Length": str(len(span))}, span, self, f"range:{url}")


@pytest.fixture
def hub():
    return FakeHub()


@pytest.fixture
def client(hub, monkeypatch):
    monkeypatch.setattr(tx, "_OPENER", hub)
    return tx.HubClient(api=hub.api)


def fetched_ranges(hub):
    out = []
    for req in hub.requests:
        if req["range"]:
            a, b = (int(p) for p in req["range"].removeprefix("bytes=").split("-"))
            out.append((a, b + 1))
    return out


# ---------------------------------------------------------------------------
# safetensors: exact ranges, zero payload
# ---------------------------------------------------------------------------

def test_safetensors_exact_ranges_zero_payload(client, hub):
    raw = st_bytes({"w": ("F16", [4, 8]), "b": ("F32", [8])},
                   metadata={"format": "pt"})
    hub.add_repo("acme/m1", "main", {"model.safetensors": raw})
    header = tx.fetch_safetensors(client, "acme/m1", "main", "model.safetensors")
    hlen = st_header_len(raw)
    assert fetched_ranges(hub) == [(0, 8), (8, 8 + hlen)]
    assert header["payload_start"] == 8 + hlen == header["file_size"] - 96
    assert client.receipt()["max_range_end_exclusive"] == 8 + hlen
    assert client.receipt()["bytes_fetched"] == 8 + hlen
    assert header["metadata"] == {"format": "pt"}
    by_name = {t["name"]: t for t in header["tensors"]}
    assert by_name["w"]["dtype"] == "F16" and by_name["w"]["shape"] == [4, 8]
    assert by_name["b"]["begin"] == 64


def test_rejected_200_body_never_read_and_no_fallback(client, hub):
    raw = st_bytes({"w": ("F16", [2])})
    url = client.resolve_url("acme/m1", "main", "model.safetensors")
    hub.add_repo("acme/m1", "main", {"model.safetensors": raw})
    hub.overrides[url] = lambda rng, data: FakeResponse(
        200, {"Content-Length": str(len(data))}, data, hub, "rejected-200")
    with pytest.raises(tx.RangeError, match="strict 206 contract forbids fallback"):
        client.fetch_range(url, 0, 8)
    assert "rejected-200" not in hub.body_reads      # body never consumed
    assert len(hub.requests) == 1                    # no full-GET retry


def test_content_range_mismatch_and_short_body_refused(client, hub):
    raw = st_bytes({"w": ("F16", [2])})
    url = client.resolve_url("acme/m1", "main", "model.safetensors")
    hub.add_repo("acme/m1", "main", {"model.safetensors": raw})
    hub.overrides[url] = lambda rng, data: FakeResponse(
        206, {"Content-Range": "bytes 0-6/1048576", "Content-Length": "7"},
        data[:7], hub, "wrong-span")
    with pytest.raises(tx.RangeError, match="does not match the requested"):
        client.fetch_range(url, 0, 8)
    assert "wrong-span" not in hub.body_reads
    hub.overrides[url] = lambda rng, data: FakeResponse(
        206, {"Content-Range": "items 0-7/1048576"}, b"", hub, "wrong-unit")
    with pytest.raises(tx.RangeError, match="not bytes"):
        client.fetch_range(url, 0, 8)
    span = raw[:8]
    hub.overrides[url] = lambda rng, data: FakeResponse(
        206, {"Content-Range": "bytes 0-7/1048576", "Content-Length": "8"},
        span[:4], hub, "short-body")
    with pytest.raises(tx.RangeError, match="returned 4 of 8"):
        client.fetch_range(url, 0, 8)


def test_star_total_accepted_and_tiny_file_refused(client, hub):
    raw = st_bytes({"w": ("F16", [2])})
    url = client.resolve_url("acme/m1", "main", "model.safetensors")
    hub.add_repo("acme/m1", "main", {"model.safetensors": raw})
    hlen = st_header_len(raw)

    def serve_star(rng, data):
        a, b = (int(p) for p in rng.removeprefix("bytes=").split("-"))
        span = data[a:b + 1]
        return FakeResponse(206, {"Content-Range": f"bytes {a}-{b}/*",
                                  "Content-Length": str(len(span))},
                            span, hub, "star")
    hub.overrides[url] = serve_star
    got = tx.fetch_safetensors(client, "acme/m1", "main", "model.safetensors")
    assert got["file_size"] is None and got["header_len"] == hlen
    hub.add_repo("acme/tiny", "main", {"model.safetensors": b"NG"})
    with pytest.raises(tx.RangeError, match="does not match"):
        tx.fetch_safetensors(client, "acme/tiny", "main", "model.safetensors")


# ---------------------------------------------------------------------------
# GGUF v2/v3: bounded header reads; tensor data never fetched
# ---------------------------------------------------------------------------

KVS = [
    ("general.architecture", "str", "m1"),
    ("m1.context_length", "u32", 512),
    ("m1.attention.head_count", "u32", 8),
    ("tokenizer.ggml.tokens", "arr_str", ["hello", "world!", "x"]),
    ("general.alignment", "u32", 32),
]
TENSORS = [("token_embd.weight", [4], 0, 0), ("output.weight", [2], 1, 16)]


def test_gguf_v3_omits_vocab_and_never_fetches_payload(client, hub):
    raw, _, data_start = gguf_bytes(3, KVS, TENSORS, payload=bytes(32))
    hub.add_repo("acme/g1", "main", {"model.gguf": raw})
    doc = tx.fetch_gguf(client, "acme/g1", "main", "model.gguf")
    assert doc["version"] == 3 and doc["data_start"] == data_start
    assert doc["metadata"]["general.architecture"] == "m1"
    assert doc["metadata"]["m1.context_length"] == 512
    assert "tokenizer.ggml.tokens" not in doc["metadata"] and doc["skipped"] == 1
    assert doc["skipped_bytes"] == sum(len(t.encode()) for t in ("hello", "world!", "x"))
    assert [(t["name"], t["type_name"], t["offset"]) for t in doc["tensors"]] == [
        ("token_embd.weight", "F32", 0), ("output.weight", "F16", 16)]
    # zero payload: every fetched byte lies before the data section
    # (buffered header reads may cross skipped-string contents; the tensor
    # data section is what must never be requested)
    assert max(end for _, end in fetched_ranges(hub)) <= data_start
    assert doc["http"]["range_requests"] == len(hub.requests)


def test_gguf_revision_diff_batches_vocab_and_stops_before_payload(client, hub):
    ends = {}
    for rev, context in (("old", 512), ("new", 1024)):
        metadata = [("custom.context", "u32", context),
                    ("tokenizer.ggml.tokens", "arr_str", ["a", "example"] * 4096)]
        raw, _, ends[rev] = gguf_bytes(3, metadata, TENSORS, payload=bytes(32))
        hub.add_repo("acme/g1", rev, {"model.gguf": raw})
    report = tx.cmd_diff(client, "acme/g1", "old", "acme/g1", "new", file="model.gguf")
    assert report["gguf"]["metadata_diff"] == [{"path": "custom.context", "a": 512, "b": 1024}]
    assert report["http"]["range_requests"] < 200
    for req in hub.requests:
        if "/resolve/" in req["url"]:
            rev = req["url"].split("/resolve/")[1].split("/")[0]
            assert int(req["range"].split("-")[1]) < ends[rev]


def test_gguf_v2_parses_and_v4_refused(client, hub):
    raw, _, _ = gguf_bytes(2, [("general.name", "str", "tiny")], TENSORS)
    hub.add_repo("acme/g2", "main", {"model.gguf": raw})
    doc = tx.fetch_gguf(client, "acme/g2", "main", "model.gguf")
    assert doc["version"] == 2 and doc["tensor_count"] == 2
    bad, _, _ = gguf_bytes(4, [("general.name", "str", "tiny")], TENSORS)
    hub.add_repo("acme/g4", "main", {"model.gguf": bad})
    with pytest.raises(tx.FormatError, match="unsupported GGUF version 4"):
        tx.fetch_gguf(client, "acme/g4", "main", "model.gguf")


# ---------------------------------------------------------------------------
# PEFT LoRA: pairs from header, cross-checked against adapter_config
# ---------------------------------------------------------------------------

LORA_CONFIG = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
               "target_modules": ["q_proj", "v_proj", "k_proj"],
               "rank_pattern": {"gate_proj": 8}, "task_type": "CAUSAL_LM"}


def _lora_adapter_bytes():
    tensors = {}
    for layer, module, rank in ((0, "q_proj", 16), (0, "v_proj", 16),
                                (1, "gate_proj", 8), (1, "down_proj", 16)):
        base = f"base_model.model.model.layers.{layer}.mlp.{module}"
        if module != "down_proj":
            base = base.replace(".mlp.", ".self_attn.")
        tensors[f"{base}.lora_A.weight"] = ("F32", [rank, 64])
        tensors[f"{base}.lora_B.weight"] = ("F32", [64, rank])
    return st_bytes(tensors, metadata={"peft": "lora"})


def test_lora_pairs_and_config_crosscheck(client, hub):
    adapter = _lora_adapter_bytes()
    config = json.dumps(LORA_CONFIG).encode()
    hub.add_repo("acme/lora", "main", {"adapter_config.json": config,
                                       "adapter_model.safetensors": adapter})
    tree = client.tree("acme/lora", "main")
    lora = tx.fetch_lora(client, "acme/lora", "main", tree)
    pairs = lora["pairs"]
    assert len(pairs) == 4
    assert pairs["base_model.model.model.layers.0.self_attn.q_proj"]["rank"] == 16
    assert pairs["base_model.model.model.layers.1.self_attn.gate_proj"]["rank"] == 8
    assert all(info["consistent"] for info in pairs.values())
    check = lora["check"]
    assert check["rank_mismatches"] == []
    assert "base_model.model.model.layers.1.mlp.down_proj" in check["unmatched_modules"]
    assert check["unmatched_config_targets"] == ["k_proj"]
    by_module = {row["module"]: row for row in check["modules"]}
    gate = "base_model.model.model.layers.1.self_attn.gate_proj"
    assert by_module[gate]["expected"] == 8 and by_module[gate]["pattern"] == "gate_proj"
    assert by_module[gate]["ok"]


# ---------------------------------------------------------------------------
# chat templates: standalone + inline unified diffs
# ---------------------------------------------------------------------------

def test_template_diff_standalone_and_inline(client, hub):
    files_a = {"chat_template.jinja": b"Hello {{name}}\nBye\n",
               "tokenizer_config.json": json.dumps(
                   {"chat_template": "x\ny\n"}).encode()}
    files_b = {"chat_template.jinja": b"Hello {{name}}\nLater\n",
               "tokenizer_config.json": json.dumps({"model_type": "m1"}).encode()}
    hub.add_repo("acme/t", "v1", files_a)
    hub.add_repo("acme/t", "v2", files_b)
    ta = tx.fetch_templates(client, "acme/t", "v1", client.tree("acme/t", "v1"))
    tb = tx.fetch_templates(client, "acme/t", "v2", client.tree("acme/t", "v2"))
    section = tx.diff_templates(ta, tb, "acme/t@v1", "acme/t@v2", context=2)
    standalone = section["standalone"]["templates"]["chat_template.jinja"]
    assert standalone["present_a"] and standalone["present_b"]
    assert "-Bye" in standalone["diff"] and "+Later" in standalone["diff"]
    assert standalone["diff"].splitlines()[0].startswith("--- ")
    inline = section["inline"]["templates"]["chat_template"]
    assert inline["present_a"] and not inline["present_b"]
    assert "-x" in inline["diff"] and "-y" in inline["diff"]


# ---------------------------------------------------------------------------
# weight identity via tree ids only
# ---------------------------------------------------------------------------

def test_weight_identity_from_tree_ids():
    ta = {"a.safetensors": {"oid": "aa", "oid_kind": "lfs-sha256", "size": 10},
          "b.safetensors": {"oid": "bb", "oid_kind": "lfs-sha256", "size": 10},
          "c.gguf": {"oid": None, "oid_kind": None, "size": 5},
          "d.bin": {"oid": "dd", "oid_kind": "git-blob-sha1", "size": 1}}
    tb = {"a.safetensors": {"oid": "aa", "oid_kind": "lfs-sha256", "size": 10},
          "b.safetensors": {"oid": "cc", "oid_kind": "lfs-sha256", "size": 10},
          "c.gguf": {"oid": None, "oid_kind": None, "size": 5},
          "e.gguf": {"oid": "ee", "oid_kind": "lfs-sha256", "size": 3}}
    rows = {row["path"]: row["status"]
            for row in tx.weight_identity(ta, tb)}
    assert rows == {"a.safetensors": "same", "b.safetensors": "different",
                    "c.gguf": "unknown", "d.bin": "only-in-a", "e.gguf": "only-in-b"}


def test_equal_headers_with_different_oids_never_claimed_equal(client, hub):
    raw = st_bytes({"w": ("F16", [4])})
    hub.add_repo("acme/rel", "v1", {"model.safetensors": raw},
                 oids={"model.safetensors": "oldoldold"})
    hub.add_repo("acme/rel", "v2", {"model.safetensors": raw},
                 oids={"model.safetensors": "newnewnew"})
    report = tx.cmd_diff(client, "acme/rel", "v1", "acme/rel", "v2",
                         file="model.safetensors")
    row = report["payload_identity"][0]
    assert row["status"] == "different" and row["oid_a"] != row["oid_b"]
    # identical headers on both sides must not soften the payload verdict
    assert report["safetensors"]["header_diff"]["headers_equal"] is True
    text = tx._render_diff(report)
    assert "[different]" in text


def test_header_diff_reports_only_changed_fields_in_name_order(client, hub):
    path = "model.safetensors"
    old = {"z": ("F16", [2]), "a": ("F16", [2]), "keep": ("F16", [1]), "old": ("F16", [1])}
    new = {"z": ("BF16", [2]), "a": ("F16", [1, 2]), "keep": ("F16", [1]), "new": ("F16", [1])}
    for rev, tensors in (("v1", old), ("v2", new)):
        hub.add_repo("acme/rel", rev, {path: st_bytes(tensors)})
    report = tx.cmd_diff(client, "acme/rel", "v1", "acme/rel", "v2", file=path)
    assert report["safetensors"]["header_diff"] == {
        "added": ["new"], "removed": ["old"], "headers_equal": False,
        "changed": [
            {"name": "a", "fields": {"shape": [[2], [1, 2]]}},
            {"name": "z", "fields": {"dtype": ["F16", "BF16"]}},
        ],
    }
    assert report["http"]["range_requests"] == 4


@pytest.mark.parametrize("delta", ["added", "removed", "changed"])
def test_single_header_delta_marks_headers_unequal(client, hub, delta):
    path = "model.safetensors"
    old, new = {"keep": ("F16", [2])}, {"keep": ("F16", [2])}
    if delta == "changed":
        new["keep"] = ("BF16", [2])
    else:
        (new if delta == "added" else old)["extra"] = ("F16", [1])
    for rev, tensors in (("v1", old), ("v2", new)):
        hub.add_repo("acme/rel", rev, {path: st_bytes(tensors)})
    report = tx.cmd_diff(client, "acme/rel", "v1", "acme/rel", "v2", file=path)
    diff = report["safetensors"]["header_diff"]
    assert diff[delta] and diff["headers_equal"] is False


# ---------------------------------------------------------------------------
# sidecars and redirects
# ---------------------------------------------------------------------------

def test_sidecar_allowlist_and_full_get(client, hub):
    hub.add_repo("acme/m1", "main", {"tokenizer_config.json": b"{}",
                                     "model.safetensors": st_bytes({"w": ("F16", [2])})})
    with pytest.raises(tx.SidecarError, match="named small text sidecars"):
        client.fetch_sidecar("acme/m1", "main", "model.safetensors")
    assert hub.requests == []  # refused before any request
    text = client.fetch_sidecar("acme/m1", "main", "tokenizer_config.json")
    assert text == "{}"
    assert hub.requests[-1]["range"] is None      # full GET, no Range header
    assert not hub.requests[-1]["auth"]           # no token configured
    with pytest.raises(tx.SidecarError, match="cap"):
        client.fetch_sidecar("acme/m1", "main", "tokenizer_config.json", cap=0)


def test_redirect_strips_auth_cross_host_keeps_same_host(hub, monkeypatch):
    monkeypatch.setattr(tx, "_OPENER", hub)
    client = tx.HubClient(api=hub.api, token="sekrit")
    raw = st_bytes({"w": ("F16", [2])})
    origin = client.resolve_url("acme/m1", "main", "model.safetensors")
    hub.add_repo("acme/m1", "main", {"model.safetensors": raw})
    cdn = "https://cdn.test/acme/m1/main/model.safetensors"
    hub.exact[cdn] = raw
    hub.redirects[origin] = cdn
    body, total = client.fetch_range(origin, 0, 8)
    assert body == raw[:8] and total == len(raw)
    assert hub.requests[0]["url"] == origin
    assert hub.requests[0]["auth"] == "Bearer sekrit"
    assert hub.requests[1]["url"] == cdn and not hub.requests[1]["auth"]
    # a same-host redirect keeps the Authorization header
    same = client.resolve_url("acme/m1", "v2", "model.safetensors")
    hub.add_repo("acme/m1", "v2", {"model.safetensors": raw})
    hub.redirects[origin] = same
    hub.requests.clear()
    client.fetch_range(origin, 0, 8)
    assert hub.requests[1]["auth"] == "Bearer sekrit"
    assert hub.requests[1]["url"] == same


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_help_and_module_entrypoint():
    with pytest.raises(SystemExit) as exc:
        tx.main(["--help"])
    assert exc.value.code == 0
    proc = subprocess.run([sys.executable, "-m", "selfforge.tensor_xray", "--help"],
                          cwd=REPO_ROOT, capture_output=True, text=True)
    assert proc.returncode == 0 and "inspect" in proc.stdout and "diff" in proc.stdout


def test_cli_inspect_json_end_to_end(hub, monkeypatch, capsys):
    monkeypatch.setattr(tx, "_OPENER", hub)
    raw = st_bytes({"w": ("F16", [4, 8])}, metadata={"format": "pt"})
    hub.add_repo("acme/m1", "main", {"model.safetensors": raw},
                 oids={"model.safetensors": "a" * 64})
    code = tx.main(["inspect", "acme/m1", "--api", hub.api, "--format", "json"])
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["schema"] == tx.SCHEMA
    assert report["safetensors"]["payload_start"] == 8 + st_header_len(raw)
    assert report["http"]["range_requests"] == 2
    assert report["tree"]["weight_files"][0]["oid_kind"] == "lfs-sha256"
    text = tx._render_inspect(report)
    assert "payload bytes read: 0" in text


def test_cli_error_names_the_refusal(hub, monkeypatch, capsys):
    monkeypatch.setattr(tx, "_OPENER", hub)
    hub.trees[("acme/empty", "main")] = []
    code = tx.main(["inspect", "acme/empty", "--api", hub.api])
    assert code == 1
    assert "tensor-xray:" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Fast GGUF reader: scalar/bool/string arrays, huge skip, tight range budget
# ---------------------------------------------------------------------------

def _gguf_rich_bytes(n_vocab=2048, huge_token_len=0):
    """Build a GGUF v3 fixture with scalar/bool/string arrays & large vocab."""
    body = bytearray()
    # 1) kept string, 2) kept u32, 3) kept f32 array, 4) kept bool array,
    # 5) kept string array (crossing buffer boundaries when large),
    # 6) skipped vocab string array, 7) skipped scores f32 array
    body += _gstr("general.architecture") + struct.pack("<I", 8) + _gstr("qwen4")
    body += _gstr("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", 32)
    body += _gstr("custom.floats") + struct.pack("<IIQ3f", 9, 6, 3, 1.5, -2.25, 3.0)
    body += _gstr("custom.flags") + struct.pack("<IIQ4B", 9, 7, 4, 1, 0, 1, 0)
    kept_strs = [f"tag-{i:04d}" for i in range(64)]
    body += _gstr("custom.tags") + struct.pack("<IIQ", 9, 8, len(kept_strs))
    for item in kept_strs:
        body += _gstr(item)
    vocab = [f"tok_{i:05d}" for i in range(n_vocab)]
    if huge_token_len > 0:
        vocab[0] = "H" * huge_token_len
    body += _gstr("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(vocab))
    for item in vocab:
        body += _gstr(item)
    scores_bytes = 4 * n_vocab
    body += _gstr("tokenizer.ggml.scores") + struct.pack("<IIQ", 9, 6, n_vocab) + (b"\0" * scores_bytes)

    tensors = [
        ("blk.0.attn_q.weight", [16, 32], 30, 0),
        ("blk.0.attn_k.weight", [8, 32], 12, 1024),
        ("output.weight", [32, 16], 1, 2048),
    ]
    for name, dims, ttype, off in tensors:
        body += _gstr(name) + struct.pack("<I", len(dims))
        body += struct.pack(f"<{len(dims)}Q", *dims)
        body += struct.pack("<IQ", ttype, off)

    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 7)
    data_start = (len(head) + len(body) + 31) // 32 * 32
    raw = head + bytes(body) + b"\0" * (data_start - len(head) - len(body)) + b"\xaa" * 128
    skipped_expected = sum(len(s.encode()) for s in vocab) + scores_bytes
    return raw, data_start, kept_strs, skipped_expected


def test_gguf_fast_reader_arrays_huge_skip_and_zero_payload(client, hub):
    raw, data_start, kept_strs, skipped_expected = _gguf_rich_bytes(
        n_vocab=4096, huge_token_len=300_000,
    )
    hub.add_repo("acme/g-rich", "main", {"model.gguf": raw})
    doc = tx.fetch_gguf(client, "acme/g-rich", "main", "model.gguf")
    assert doc["version"] == 3 and doc["data_start"] == data_start
    assert doc["metadata"]["general.architecture"] == "qwen4"
    assert doc["metadata"]["custom.floats"] == pytest.approx([1.5, -2.25, 3.0])
    assert doc["metadata"]["custom.flags"] == [True, False, True, False]
    assert doc["metadata"]["custom.tags"] == kept_strs
    assert "tokenizer.ggml.tokens" not in doc["metadata"]
    assert "tokenizer.ggml.scores" not in doc["metadata"]
    assert doc["skipped"] == 2
    assert doc["skipped_bytes"] == skipped_expected
    assert [(t["name"], t["dims"], t["type_name"], t["offset"]) for t in doc["tensors"]] == [
        ("blk.0.attn_q.weight", [16, 32], "BF16", 0),
        ("blk.0.attn_k.weight", [8, 32], "Q4_K", 1024),
        ("output.weight", [32, 16], "F16", 2048),
    ]
    # Strict zero-payload contract + huge token body & scores were skipped over HTTP
    assert max(end for _, end in fetched_ranges(hub)) <= data_start
    assert doc["http"]["bytes_fetched"] < data_start - 250_000
    assert doc["http"]["range_requests"] < 20


def test_gguf_truncated_file_under_24_bytes_refused(client, hub):
    hub.add_repo("acme/g-short", "main", {"bad.gguf": b"NOPE1234"})
    with pytest.raises(tx.FormatError, match="bad GGUF magic"):
        tx.fetch_gguf(client, "acme/g-short", "main", "bad.gguf",
                      tree_entry={"size": 8})
    hub.add_repo("acme/g-trunc", "main", {"trunc.gguf": b"GGUF\x03\x00\x00\x00"})
    with pytest.raises(tx.FormatError, match="smaller than the 24-byte header"):
        tx.fetch_gguf(client, "acme/g-trunc", "main", "trunc.gguf",
                      tree_entry={"size": 8})


# ---------------------------------------------------------------------------
# Sharded safetensors: model.safetensors.index.json + OID-skipping diff
# ---------------------------------------------------------------------------

def _sharded_repo(n_shards=8, *, changed_shard=None, moved_tensor=False,
                  extra_unindexed=False):
    files = {}
    oids = {}
    weight_map = {}
    for i in range(1, n_shards + 1):
        shard = f"model-{i:05d}-of-{n_shards:05d}.safetensors"
        tname = f"model.layers.{i}.weight"
        shape = [8, 16] if (changed_shard == i) else [4, 16]
        tensors = {tname: ("BF16", shape)}
        if i == 1 and not moved_tensor:
            tensors["model.embed_tokens.weight"] = ("BF16", [16, 16])
            weight_map["model.embed_tokens.weight"] = shard
        elif i == changed_shard and moved_tensor:
            tensors["model.embed_tokens.weight"] = ("BF16", [16, 16])
            weight_map["model.embed_tokens.weight"] = shard
        weight_map[tname] = shard
        files[shard] = st_bytes(tensors, metadata={"shard": str(i)})
        oids[shard] = f"{'ff' if changed_shard == i else 'aa'}{i:062d}"
    if extra_unindexed:
        files["stray.safetensors"] = st_bytes({"stray": ("F16", [2, 2])})
        oids["stray.safetensors"] = "cc" * 32
    index = {"metadata": {"total_size": 123456}, "weight_map": weight_map}
    files["model.safetensors.index.json"] = json.dumps(index).encode()
    oids["model.safetensors.index.json"] = "99" * 32 if changed_shard else "88" * 32
    return files, oids


def test_sharded_safetensors_inspect_and_all_shards(client, hub):
    files, oids = _sharded_repo(n_shards=4, extra_unindexed=True)
    hub.add_repo("acme/sharded", "main", files, oids=oids)

    # Default inspect reads ONLY the index sidecar (0 Range requests, 0 payload)
    report = tx.cmd_inspect(client, "acme/sharded", "main")
    assert report["artifact"] == {
        "kind": "safetensors_sharded", "path": "model.safetensors.index.json",
    }
    sharded = report["sharded_safetensors"]
    assert sharded["shard_count"] == 4
    assert sharded["tensor_count"] == 5
    assert any("unindexed safetensors shard" in a for a in sharded["anomalies"])
    assert report["http"]["range_requests"] == 0
    assert "payload bytes read: 0" in tx._render_inspect(report)

    # --all-shards fetches every indexed shard header via strict 206 Ranges
    hub.requests.clear()
    c2 = tx.HubClient(api=hub.api)
    report_all = tx.cmd_inspect(c2, "acme/sharded", "main", all_shards=True)
    assert len(report_all["sharded_safetensors"]["shard_headers"]) == 4
    assert report_all["http"]["range_requests"] == 8  # 2 range reqs per shard
    for shard_name, hdr in report_all["sharded_safetensors"]["shard_headers"].items():
        assert hdr["payload_start"] == 8 + st_header_len(files[shard_name])


def test_sharded_safetensors_diff_skips_unchanged_shards_by_oid(client, hub):
    files_a, oids_a = _sharded_repo(n_shards=8)
    files_b, oids_b = _sharded_repo(n_shards=8, changed_shard=3)
    hub.add_repo("acme/big", "v1", files_a, oids=oids_a)
    hub.add_repo("acme/big", "v2", files_b, oids=oids_b)

    report = tx.cmd_diff(client, "acme/big", "v1", "acme/big", "v2")
    sharded = report["sharded_safetensors"]
    assert sharded["shard_count"] == [8, 8]
    assert len(sharded["shards_skipped_unchanged"]) == 7
    assert sharded["shards_inspected"] == ["model-00003-of-00008.safetensors"]
    # Exactly 4 Range requests total (2 on v1 + 2 on v2 for shard 3 ONLY!)
    assert report["http"]["range_requests"] == 4
    shard_diff = sharded["shard_header_diffs"]["model-00003-of-00008.safetensors"]
    assert shard_diff["header_diff"]["changed"][0]["name"] == "model.layers.3.weight"
    assert shard_diff["header_diff"]["changed"][0]["fields"]["shape"] == [[4, 16], [8, 16]]
    text = tx._render_diff(report)
    assert "skipped unchanged (identical OID): 7" in text


def test_unindexed_sharded_safetensors_still_refuses_without_file(client, hub):
    hub.add_repo("acme/no-idx", "main", {
        "shard-1.safetensors": st_bytes({"a": ("F16", [2, 2])}),
        "shard-2.safetensors": st_bytes({"b": ("F16", [2, 2])}),
    })
    with pytest.raises(tx.HubError, match="sharded safetensors"):
        tx.cmd_inspect(client, "acme/no-idx", "main")


# ---------------------------------------------------------------------------
# #18040 Surgical Full-Attention LoRA Audit & Zero-SVD Rank-Concat Preflight
# ---------------------------------------------------------------------------

QWEN4_HYBRID_CONFIG = {
    "model_type": "qwen4_moe",
    "text_config": {
        "model_type": "qwen4_moe_text",
        "num_hidden_layers": 4,
        "layer_types": [
            "linear_attention", "indexed_attention",
            "linear_attention", "full_attention",
        ],
    },
}


def _surgical_lora_bytes(layers=(1, 3), *, rank=32, dtype="BF16",
                         in_dim=64, out_dim=64, extra_modules=(),
                         extra_raw_tensors=None, mixed_rank_layer=None):
    tensors = {}
    for layer in layers:
        r = mixed_rank_layer if (mixed_rank_layer is not None and layer == layers[-1]) else rank
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = f"base_model.model.model.language_model.layers.{layer}.self_attn.{proj}"
            tensors[f"{mod}.lora_A.weight"] = (dtype, [r, in_dim])
            tensors[f"{mod}.lora_B.weight"] = (dtype, [out_dim, r])
    for mod in extra_modules:
        tensors[f"{mod}.lora_A.weight"] = (dtype, [rank, in_dim])
        tensors[f"{mod}.lora_B.weight"] = (dtype, [out_dim, rank])
    if extra_raw_tensors:
        tensors.update(extra_raw_tensors)
    return st_bytes(tensors)


def test_surgical_lora_audit_compliant_via_base_repo_and_zero_base_weights(client, hub):
    adapter = _surgical_lora_bytes(layers=(1, 3), rank=32, dtype="BF16")
    adapter_cfg = {"r": 32, "lora_alpha": 64, "lora_dropout": 0.0,
                   "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]}
    hub.add_repo("acme/qwen4-base", "v1", {
        "config.json": json.dumps(QWEN4_HYBRID_CONFIG).encode(),
        "model.safetensors": st_bytes({"huge": ("BF16", [16, 16])}),
    })
    hub.add_repo("acme/surgical-lora", "main", {
        "adapter_config.json": json.dumps(adapter_cfg).encode(),
        "adapter_model.safetensors": adapter,
    })

    report = tx.cmd_inspect(
        client, "acme/surgical-lora", "main", base_repo="acme/qwen4-base@v1",
    )
    check = report["lora"]["check"]
    assert check["effective_scale"] == pytest.approx(2.0)
    scope = check["surgical_scope"]
    assert scope["config_checked"] is True
    assert scope["hybrid"] is True
    assert scope["surgical_compliant"] is True
    assert scope["declared_full_attention_layers"] == [1, 3]
    assert scope["covered_full_attention_layers"] == [1, 3]
    assert scope["missing_full_attention_layers"] == []
    assert scope["out_of_scope_modules"] == []
    # Base model's weight file was NEVER requested; only config.json sidecar
    assert all("qwen4-base" not in req["url"] or req["url"].endswith("/config.json")
               for req in hub.requests)
    assert "#18040 surgical scope: compliant" in tx._render_inspect(report)


def test_surgical_lora_audit_catches_leaks_and_missing_layers(client, hub):
    leaks = (
        "base_model.model.model.language_model.layers.0.self_attn.q_proj",
        "base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv",
        "base_model.model.model.language_model.layers.1.mlp.gate_proj",
        "base_model.model.model.visual.layers.1.self_attn.q_proj",
        "base_model.model.model.language_model.mtp.layers.1.self_attn.q_proj",
    )
    adapter = _surgical_lora_bytes(layers=(1,), rank=16, extra_modules=leaks)
    adapter_cfg = {"r": 16, "lora_alpha": 32, "use_rslora": True,
                   "target_modules": "all-linear"}
    hub.add_repo("acme/leaky-lora", "main", {
        "config.json": json.dumps(QWEN4_HYBRID_CONFIG).encode(),
        "adapter_config.json": json.dumps(adapter_cfg).encode(),
        "adapter_model.safetensors": adapter,
    })

    report = tx.cmd_inspect(client, "acme/leaky-lora", "main")
    check = report["lora"]["check"]
    assert check["effective_scale"] == pytest.approx(32 / (16 ** 0.5))
    scope = check["surgical_scope"]
    assert scope["surgical_compliant"] is False
    assert scope["missing_full_attention_layers"] == [3]
    assert set(scope["out_of_scope_modules"]) == set(leaks)
    assert "#18040 surgical scope: NON-COMPLIANT" in tx._render_inspect(report)


def test_surgical_lora_audit_flags_undeclared_hybrid_schedule():
    from selfforge.lora_scope import audit_lora_surgical_scope

    cfg_missing = {"model_type": "qwen3_5_text", "num_hidden_layers": 4}
    res = audit_lora_surgical_scope(
        ["base_model.model.model.layers.1.self_attn.q_proj"], base_config=cfg_missing,
    )
    assert res["hybrid"] is True
    assert res["schedule_missing"] is True
    assert res["surgical_compliant"] is False

    dense_cfg = {"model_type": "llama", "num_hidden_layers": 2}
    res_dense = audit_lora_surgical_scope(
        ["base_model.model.model.layers.0.self_attn.q_proj",
         "base_model.model.model.layers.1.self_attn.q_proj"],
        base_config=dense_cfg,
    )
    assert res_dense["hybrid"] is False and res_dense["surgical_compliant"] is True


def test_surgical_lora_audit_reports_malformed_base_config_fields():
    from selfforge.lora_scope import audit_lora_surgical_scope

    for bad_cfg in (
        {"layer_types": 5},
        {"layer_types": [["full_attention"], ["linear_attention"]]},
        {"attn_layer_indices": 3},
        {"attn_layer_indices": [0, "1", 2]},
        {"layers_block_type": "full_attention"},
    ):
        res = audit_lora_surgical_scope(
            ["base_model.model.model.layers.0.self_attn.q_proj"], base_config=bad_cfg,
        )
        assert res["schedule_error"] is not None
        assert res["surgical_compliant"] is False


@pytest.mark.parametrize("override", [
    {"peft_type": "IA3"},
    {"rank_pattern": {"q_proj": 16}},
    {"alpha_pattern": {"q_proj": 64}},
    {"layer_replication": [[0, 2]]},
])
def test_rank_concat_preflight_refuses_unsupported_adapter_config(client, hub, override):
    for label, config in (("plain", {}), ("override", override)):
        hub.add_repo(f"acme/{label}", "main", {
            "adapter_config.json": json.dumps({"r": 16, "lora_alpha": 32, **config}).encode(),
            "adapter_model.safetensors": _surgical_lora_bytes(rank=16, dtype="BF16"),
        })
    report = tx.cmd_diff(client, "acme/plain", "main", "acme/override", "main")
    compat = report["lora"]["rank_concat_compat"]
    assert not compat["compatible"]
    assert next(iter(override)) in " ".join(compat["reasons"])


def test_lora_diff_zero_svd_rank_concat_compat_and_refusals(client, hub):
    # Compatible heterogeneous ranks (16 + 32 -> 48) and alphas (32, 96 -> 96.0)
    hub.add_repo("acme/qwen4-base", "main", {
        "config.json": json.dumps(QWEN4_HYBRID_CONFIG).encode(),
    })
    hub.add_repo("acme/sft", "main", {
        "adapter_config.json": json.dumps({"r": 16, "lora_alpha": 32}).encode(),
        "adapter_model.safetensors": _surgical_lora_bytes(rank=16, dtype="BF16"),
    })
    hub.add_repo("acme/rl", "main", {
        "adapter_config.json": json.dumps({"r": 32, "lora_alpha": 96}).encode(),
        "adapter_model.safetensors": _surgical_lora_bytes(rank=32, dtype="BF16"),
    })

    report = tx.cmd_diff(
        client, "acme/sft", "main", "acme/rl", "main", base_repo="acme/qwen4-base",
    )
    compat = report["lora"]["rank_concat_compat"]
    assert compat["compatible"] is True
    assert compat["output_r"] == 48
    assert compat["output_lora_alpha"] == pytest.approx(96.0)
    assert compat["module_count"] == 8
    # 8 modules * (64 + 64) * 48 * 2 bytes (BF16)
    assert compat["estimated_payload_bytes"] == 8 * 128 * 48 * 2
    assert report["lora"]["surgical_scope"]["a"]["surgical_compliant"] is True
    assert report["lora"]["surgical_scope"]["b"]["surgical_compliant"] is True
    text = tx._render_diff(report)
    assert "zero-SVD rank-concat: compatible -> r=48" in text

    # Incompatible cases: DoRA / auxiliary tensor, dtype mismatch, mixed rank, RS-LoRA
    hub.add_repo("acme/rl-bad", "main", {
        "adapter_config.json": json.dumps({"r": 16, "lora_alpha": 32, "use_dora": True}).encode(),
        "adapter_model.safetensors": _surgical_lora_bytes(
            rank=16, dtype="F32", mixed_rank_layer=8,
            extra_raw_tensors={"m.lora_magnitude_vector.weight": ("F32", [64])},
        ),
    })
    bad_report = tx.cmd_diff(client, "acme/sft", "main", "acme/rl-bad", "main")
    bad_compat = bad_report["lora"]["rank_concat_compat"]
    assert bad_compat["compatible"] is False
    joined = " | ".join(bad_compat["reasons"])
    assert "DoRA" in joined
    assert "auxiliary/non-LoRA" in joined
    assert "uniform parent rank" in joined
    assert "dtype mismatch" in joined
    assert "INCOMPATIBLE" in tx._render_diff(bad_report)
