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
