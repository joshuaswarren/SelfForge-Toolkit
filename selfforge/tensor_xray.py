"""Remote release/LoRA/chat-template inspector and differ over HTTP Range reads.

    python -m selfforge.tensor_xray --help
    python -m selfforge.tensor_xray inspect OWNER/REPO@main --file model-00001-of-00002.safetensors
    python -m selfforge.tensor_xray inspect OWNER/REPO                       # auto-detect kind from the tree
    python -m selfforge.tensor_xray diff OWNER/REPO@v1 OWNER/REPO@v2
    python -m selfforge.tensor_xray diff OWNER/REPO@v1 OWNER/REPO@v2 --file adapter_model.safetensors --context 5

Answers "what changed in this release?" without ever downloading weight
payloads. Every artifact byte is fetched with a byte-exact HTTP Range
request against ``{api}/{repo}/resolve/{rev}/{path}``:

Safetensors       the 8-byte header length, then exactly the JSON header:
                  dtype/shape/data_offsets per tensor plus ``__metadata__``.
GGUF v2/v3        metadata and tensor directory; large tokenizer vocabulary
                  arrays are not included in the report. Read-ahead is
                  limited to guaranteed header bytes, never tensor data.
PEFT LoRA         ``adapter_config.json`` (a named small text sidecar) plus
                  rank/target pairs read from the adapter safetensors header.
Chat templates    standalone (``chat_template.jinja`` / ``chat_template.json``)
                  and inline (``tokenizer_config.json``) templates, diffed
                  with unified diffs.
Weight identity   HF tree entry ids (LFS sha256 or git blob sha1) compared
                  across revisions. Equal safetensors headers never imply
                  equal payloads: payload identity is claimed only from tree
                  ids, reported as "different", or reported as "unknown".

Strictness contract, no fallbacks:

- A ranged read sends ``Range: bytes=start-end`` and accepts *only* a
  ``206`` whose ``Content-Range`` matches the requested span exactly; a
  ``200`` (or any other status) is refused before a single body byte is
  read, and nothing is retried as a full GET.
- Full GETs without Range are allowed only for named small text sidecars
  (adapter config, chat templates, tokenizer config), capped in size.
- Auth (``--token`` / ``HF_TOKEN``) is sent only to the API host; redirects
  are followed manually and the ``Authorization`` header is re-attached
  only when the redirect stays on that host, so HF's CDN hop never sees it.

The HTTP surface is injectable (an object with ``.open(request, timeout)``),
so the tests exercise the whole module offline against tiny generated
fixtures and can prove which bytes were and were not requested.

Adapts the HF tree, header and PEFT inspection design from tensor-xray
(jacksonjp0311-gif/tensor-xray, d564988). Report schema: ``selfforge/tensor-xray/v1``.
"""
from __future__ import annotations

import argparse
import difflib
import http.client
import json
import os
import re
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request

SCHEMA = "selfforge/tensor-xray/v1"
DEFAULT_API = "https://huggingface.co"
USER_AGENT = "selfforge-tensor-xray/1"
MAX_REDIRECTS = 5
# Per-request caps: ranged reads and unbounded-GET sidecars both refuse past
# these before reading. Metadata-scale, never weight-scale.
MAX_RANGE_BYTES = 32 << 20
MAX_SFT_HEADER = 32 << 20
MAX_SIDECAR = 2 << 20
MAX_API_JSON = 8 << 20
MAX_TREE_ENTRIES = 50_000
MAX_GGUF_STRING = 1 << 20
MAX_GGUF_ARRAY = 1 << 22
MAX_GGUF_KV = 1_000_000
MAX_GGUF_TENSORS = 1_000_000
MAX_GGUF_DIMS = 16

# The only files that may be fetched with a plain full GET (no Range):
# small text sidecars, by exact basename, size-capped.
FULL_GET_SIDECARS = frozenset({
    "adapter_config.json",
    "chat_template.jinja",
    "chat_template.json",
    "model.safetensors.index.json",
    "tokenizer_config.json",
})

WEIGHT_SUFFIXES = (".safetensors", ".gguf", ".bin", ".pt", ".pth", ".ckpt")

_GGUF_VOCAB_KEYS = {"tokenizer.ggml.tokens", "tokenizer.ggml.merges",
                    "tokenizer.ggml.token_type", "tokenizer.ggml.scores"}
_GGUF_HEADER_LIMIT = 64 << 20

GGUF_MAGIC = b"GGUF"
GGUF_VERSIONS = (2, 3)
GGUF_SCALAR = {  # type id -> (struct format, byte size); bool is 1 byte
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
    4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<B", 1),
    10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
}
GGUF_TYPE_NAMES = {
    0: "u8", 1: "i8", 2: "u16", 3: "i16", 4: "u32", 5: "i32",
    6: "f32", 7: "bool", 8: "string", 9: "array",
    10: "u64", 11: "i64", 12: "f64",
}
GGUF_TENSOR_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 30: "BF16",
}

DTYPE_SIZES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1,
    "U64": 8, "U32": 4, "U16": 2, "U8": 1,
    "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1,
}

ST_TENSOR_KEY = re.compile(
    r"^(?P<module>.+)\.lora_(?P<side>embedding_A|embedding_B|A|B)(?:\..+)?$")
CONTENT_RANGE = re.compile(
    r"^(?P<unit>[A-Za-z]+)\s+(?P<start>\d+)-(?P<end>\d+)/(?P<total>\d+|\*)$")


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------

class TensorXrayError(Exception):
    """Base: every failure names what happened and why it was refused."""


class RangeError(TensorXrayError):
    """A ranged read violated the strict contract (no fallback is attempted)."""


class SidecarError(TensorXrayError):
    """A full GET was attempted on something that is not a named small sidecar."""


class HubError(TensorXrayError):
    """The Hub API/response was missing, too large, or errored."""


class FormatError(TensorXrayError):
    """Fetched bytes do not parse as the claimed format."""


# ---------------------------------------------------------------------------
# HTTP client
# ---------------------------------------------------------------------------

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse urllib's auto-redirect: it forwards Authorization headers."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _open(req, timeout):
    return _OPENER.open(req, timeout=timeout)


def _same_host(url, base):
    to, origin = urllib.parse.urlsplit(url), urllib.parse.urlsplit(base)
    return (to.scheme, to.netloc) == (origin.scheme, origin.netloc)


def _read_bounded(resp, cap):
    """Read at most ``cap`` bytes; never a byte more (callers check length)."""
    out = bytearray()
    while len(out) < cap:
        chunk = resp.read(min(65536, cap - len(out)))
        if not chunk:
            break
        out += chunk
    return bytes(out)


class HubClient:
    """Range-only artifact reads, allowlisted sidecar GETs, auth-safe redirects."""

    def __init__(self, api=DEFAULT_API, token=None, timeout=30):
        self.api = api.rstrip("/")
        self.token = token or None
        self.timeout = timeout
        self.log = []            # every request: url / range header / auth sent
        self.range_requests = 0
        self.bytes_fetched = 0
        self.max_range_end = 0
        self.full_gets = []

    # -- URLs --------------------------------------------------------------

    def resolve_url(self, repo, rev, path):
        quoted = "/".join(urllib.parse.quote(part, safe="") for part in path.split("/"))
        return (f"{self.api}/{urllib.parse.quote(repo, safe='/')}"
                f"/resolve/{urllib.parse.quote(rev, safe='')}/{quoted}")

    def tree_url(self, repo, rev):
        return (f"{self.api}/api/models/{urllib.parse.quote(repo, safe='/')}"
                f"/tree/{urllib.parse.quote(rev, safe='')}?recursive=true")

    # -- core request ------------------------------------------------------

    def _request(self, url, range_header=None, hops=0):
        """One GET; redirects are followed manually so auth never crosses hosts."""
        if hops > MAX_REDIRECTS:
            raise HubError(f"{url}: more than {MAX_REDIRECTS} redirects")
        headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
        if range_header:
            headers["Range"] = range_header
        # Auth is re-decided per hop: sent only to the configured API host.
        if self.token and _same_host(url, self.api):
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(url, headers=headers, method="GET")
        self.log.append({"url": url, "range": range_header,
                         "auth": "Authorization" in headers})
        try:
            resp = _open(req, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            if 300 <= exc.code < 400:
                location = exc.headers.get("Location")
                exc.close()
                if not location:
                    raise HubError(f"{url}: redirect without Location") from None
                return self._request(urllib.parse.urljoin(url, location),
                                     range_header=range_header, hops=hops + 1)
            exc.close()
            raise HubError(f"{url}: HTTP {exc.code} {exc.reason}") from None
        status = getattr(resp, "status", 200)
        if 300 <= status < 400:
            location = resp.headers.get("Location")
            self._close(resp)
            if not location:
                raise HubError(f"{url}: redirect without Location")
            return self._request(urllib.parse.urljoin(url, location),
                                 range_header=range_header, hops=hops + 1)
        return resp

    @staticmethod
    def _close(resp):
        try:
            resp.close()
        except Exception:  # noqa: BLE001 - closing a fake/error body is best effort
            pass

    # -- ranged artifact reads --------------------------------------------

    def fetch_range(self, url, start, stop_excl):
        """Exactly ``stop_excl - start`` bytes via a strict 206, or refuse."""
        span = stop_excl - start
        if span <= 0:
            raise RangeError(f"empty range {start}..{stop_excl} refused")
        if span > MAX_RANGE_BYTES:
            raise RangeError(f"{url}: {span}-byte range exceeds the "
                             f"{MAX_RANGE_BYTES}-byte per-read cap")
        resp = self._request(url, range_header=f"bytes={start}-{stop_excl - 1}")
        status = getattr(resp, "status", 200)
        if status != 206:
            # Checked before any body read: a 200 answer to a ranged request
            # is the payload stream; it must not be consumed and not retried.
            self._close(resp)
            raise RangeError(
                f"{url}: ranged read bytes {start}-{stop_excl - 1} got HTTP "
                f"{status}; strict 206 contract forbids fallback")
        try:
            total = _check_content_range(resp.headers.get("Content-Range"),
                                         start, stop_excl - 1, url)
            if total is not None and (total < stop_excl or (start == 0 and total == stop_excl)):
                raise RangeError(f"{url}: invalid or whole-file Content-Range")
            body = _read_bounded(resp, span)
        finally:
            self._close(resp)
        if len(body) != span:
            raise RangeError(
                f"{url}: bytes {start}-{stop_excl - 1} returned {len(body)} "
                f"of {span} bytes (truncated or shorter than requested)")
        self.range_requests += 1
        self.bytes_fetched += span
        self.max_range_end = max(self.max_range_end, stop_excl)
        return body, total

    # -- bounded full GETs -------------------------------------------------

    def _tree_page(self, url):
        resp = self._request(url)
        status = getattr(resp, "status", 200)
        if status != 200:
            self._close(resp)
            raise HubError(f"{url}: HTTP {status}")
        link = resp.headers.get("Link", "")
        body = _read_bounded(resp, MAX_API_JSON + 1)
        self._close(resp)
        if len(body) > MAX_API_JSON:
            raise HubError(f"{url}: tree page exceeds {MAX_API_JSON} bytes")
        self.full_gets.append(url)
        self.bytes_fetched += len(body)
        try:
            entries = json.loads(body)
        except json.JSONDecodeError as exc:
            raise HubError(f"{url}: JSON does not parse: {exc}") from None
        page = re.search(r'<([^>]+)>;\s*rel="next"', link)
        return entries, urllib.parse.urljoin(url, page[1]) if page else None

    def fetch_sidecar(self, repo, rev, path, cap=MAX_SIDECAR):
        base = path.rsplit("/", 1)[-1]
        if base not in FULL_GET_SIDECARS:
            raise SidecarError(
                f"{path}: full GETs are allowed only for named small text "
                f"sidecars {sorted(FULL_GET_SIDECARS)}; read it via Range")
        url = self.resolve_url(repo, rev, path)
        resp = self._request(url)
        status = getattr(resp, "status", 200)
        if status != 200:
            self._close(resp)
            raise HubError(f"{path}: HTTP {status}")
        length = resp.headers.get("Content-Length")
        if length is not None and length.isdigit() and int(length) > cap:
            self._close(resp)
            raise SidecarError(f"{path}: {length} bytes exceeds the "
                               f"{cap}-byte sidecar cap")
        body = _read_bounded(resp, cap + 1)
        self._close(resp)
        if len(body) > cap:
            raise SidecarError(f"{path}: larger than the {cap}-byte sidecar cap")
        self.full_gets.append(path)
        self.bytes_fetched += len(body)
        return body.decode("utf-8", "replace")

    def tree(self, repo, rev):
        url = initial = self.tree_url(repo, rev)
        out, seen, count = {}, set(), 0
        while url:
            if url in seen or urllib.parse.urlsplit(url)._replace(query="") != urllib.parse.urlsplit(initial)._replace(query=""):
                raise HubError(f"invalid pagination link for {repo}@{rev}")
            seen.add(url)
            entries, url = self._tree_page(url)
            if not isinstance(entries, list):
                raise HubError(f"tree API for {repo}@{rev} returned no listing")
            count += len(entries)
            if count > MAX_TREE_ENTRIES or (url and not entries):
                raise HubError(f"tree for {repo}@{rev} exceeds the listing limit or has an empty page")
            for entry in entries:
                if entry.get("type") != "file":
                    continue
                lfs = entry.get("lfs") or {}
                oid = lfs.get("oid") or entry.get("oid")
                kind = "lfs-sha256" if lfs.get("oid") else "git-blob-sha1" if entry.get("oid") else None
                out[entry["path"]] = {"size": entry.get("size"), "oid": oid, "oid_kind": kind}
        return out

    def receipt(self):
        return {
            "requests": len(self.log),
            "range_requests": self.range_requests,
            "bytes_fetched": self.bytes_fetched,
            "full_gets": list(self.full_gets),
            "max_range_end_exclusive": self.max_range_end,
        }


def _check_content_range(header, start, end_incl, url):
    """Validate a 206's Content-Range; return the declared total (or None)."""
    if not header:
        raise RangeError(f"{url}: 206 without a Content-Range header")
    match = CONTENT_RANGE.fullmatch(header.strip())
    if not match:
        raise RangeError(f"{url}: unparseable Content-Range {header!r}")
    if match.group("unit").lower() != "bytes":
        raise RangeError(f"{url}: Content-Range unit {match.group('unit')!r} "
                         "is not bytes")
    got = (int(match.group("start")), int(match.group("end")))
    if got != (start, end_incl):
        raise RangeError(
            f"{url}: Content-Range {header!r} does not match the requested "
            f"bytes {start}-{end_incl}")
    total = match.group("total")
    return None if total == "*" else int(total)


def _env_token():
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


# ---------------------------------------------------------------------------
# safetensors: prefix + JSON offsets
# ---------------------------------------------------------------------------

def _validate_st_header(doc, path):
    if not isinstance(doc, dict):
        raise FormatError(f"{path}: safetensors header is not a JSON object")
    metadata = doc.pop("__metadata__", None)
    if metadata is not None and not isinstance(metadata, dict):
        metadata = None
    tensors = []
    anomalies = []
    for name, spec in doc.items():
        if not isinstance(spec, dict):
            anomalies.append(f"{name}: header entry is not an object")
            continue
        dtype, shape, offsets = spec.get("dtype"), spec.get("shape"), spec.get("data_offsets")
        if not isinstance(dtype, str) or not isinstance(shape, list):
            anomalies.append(f"{name}: missing dtype/shape")
            continue
        if (not isinstance(offsets, list) or len(offsets) != 2
                or not all(isinstance(v, int) for v in offsets)):
            anomalies.append(f"{name}: bad data_offsets {offsets!r}")
            continue
        begin, end = offsets
        if begin < 0 or end < begin:
            anomalies.append(f"{name}: negative or inverted offsets {offsets}")
            continue
        tensors.append({"name": name, "dtype": dtype, "shape": shape,
                        "begin": begin, "end": end})
    tensors.sort(key=lambda t: (t["begin"], t["name"]))
    return tensors, metadata, anomalies


def fetch_safetensors(client, repo, rev, path, tree_entry=None,
                      max_header=MAX_SFT_HEADER):
    """Read the 8-byte length prefix, then exactly the header JSON. No payload."""
    url = client.resolve_url(repo, rev, path)
    prologue, total = client.fetch_range(url, 0, 8)
    (header_len,) = struct.unpack("<Q", prologue)
    if header_len <= 0 or header_len > max_header:
        raise FormatError(f"{path}: implausible safetensors header length "
                          f"{header_len} (cap {max_header})")
    if total is not None and 8 + header_len > total:
        raise FormatError(f"{path}: header length {header_len} runs past the "
                          f"{total}-byte file")
    raw, header_total = client.fetch_range(url, 8, 8 + header_len)
    if total is not None and header_total is not None and total != header_total:
        raise RangeError(f"{path}: file size changed between range requests")
    try:
        doc = json.loads(raw.decode("utf-8", "replace"))
    except json.JSONDecodeError as exc:
        raise FormatError(f"{path}: header JSON does not parse: {exc}") from None
    file_size = header_total if header_total is not None else total
    payload_start = 8 + header_len
    if file_size is not None and payload_start > file_size:
        raise FormatError(f"{path}: header ends at {payload_start} past the "
                          f"{file_size}-byte file")
    tensors, metadata, anomalies = _validate_st_header(doc, path)
    for t in tensors:
        if file_size is not None and payload_start + t["end"] > file_size:
            anomalies.append(f"{t['name']}: offsets run past EOF")
    return {
        "path": path, "file_size": file_size, "header_len": header_len,
        "payload_start": payload_start,
        "tensor_count": len(tensors), "tensors": tensors,
        "metadata": metadata, "anomalies": anomalies,
        "read_window": [0, payload_start],
        "tree_entry": tree_entry,
    }


# ---------------------------------------------------------------------------
# GGUF v2/v3: metadata + tensor directory via exact reads
# ---------------------------------------------------------------------------

class _RangeReader:
    """GGUF cursor with read-ahead bounded by the format's minimum field sizes."""

    def __init__(self, fetch, size=None):
        self._fetch = fetch      # (start, stop_excl) -> (body, total)
        self.size = size
        self.pos = 0
        self.requests = 0
        self.fetched = 0
        self.skipped = 0
        self.max_end = -1
        self._start = 0
        self._buffer = bytearray()

    def prefetch(self, n):
        end = self.pos + n
        if end > _GGUF_HEADER_LIMIT or (self.size is not None and end > self.size):
            raise FormatError(f"GGUF header read through byte {end} exceeds file or header limit")
        if self.pos > self._start + len(self._buffer):
            self._start = self.pos
            self._buffer.clear()
        start = self._start + len(self._buffer)
        while start < end:
            stop = min(end, start + MAX_RANGE_BYTES)
            body, total = self._fetch(start, stop)
            if total is not None:
                if self.size is not None and self.size != total:
                    raise RangeError("GGUF file size changed between range requests")
                self.size = total
            self._buffer.extend(body)
            self.requests += 1
            self.fetched += len(body)
            self.max_end = stop
            start = stop

    def hint(self, n):
        if self._start + len(self._buffer) - self.pos < min(4096, n // 2):
            self.prefetch(min(n, 256 << 10))

    def read(self, n):
        self.prefetch(n)
        start = self.pos - self._start
        self.pos += n
        return self._buffer[start:start + n]

    def skip(self, n):
        if n < 0:
            raise FormatError(f"negative GGUF skip {n}")
        end = self.pos + n
        if self.size is not None and end > self.size:
            raise FormatError(f"GGUF skip to {end} runs past the "
                              f"{self.size}-byte file")
        self.pos = end
        self.skipped += n


def _gguf_string(reader):
    (n,) = struct.unpack("<Q", reader.read(8))
    if n > MAX_GGUF_STRING:
        raise FormatError(f"GGUF string of {n} bytes exceeds cap")
    return reader.read(n).decode("utf-8", "replace")


def _gguf_skip_string(reader):
    (n,) = struct.unpack("<Q", reader.read(8))
    if n > MAX_GGUF_STRING:
        raise FormatError(f"GGUF string of {n} bytes exceeds cap")
    reader.skip(n)


def _gguf_value(reader, vtype):
    """Read a kept primitive, string, or flat array."""
    if vtype in GGUF_SCALAR:
        fmt, size = GGUF_SCALAR[vtype]
        value, = struct.unpack(fmt, reader.read(size))
        return bool(value) if vtype == 7 else value
    if vtype == 8:
        return _gguf_string(reader)
    if vtype == 9:
        etype, count = struct.unpack("<IQ", reader.read(12))
        if count > MAX_GGUF_ARRAY:
            raise FormatError(f"GGUF array of {count} items exceeds cap")
        if etype in GGUF_SCALAR:
            fmt, width = GGUF_SCALAR[etype]
            return [bool(v) if etype == 7 else v for (v,) in struct.iter_unpack(fmt, reader.read(count * width))]
        if etype == 8:
            values = []
            for left in range(count, 0, -1):
                reader.hint(left * 8)
                values.append(_gguf_string(reader))
            return values
        raise FormatError(f"unknown GGUF array element type {etype}")
    raise FormatError(f"unknown GGUF value type {vtype}")


def _gguf_skip_value(reader, vtype):
    """Advance past an unkept value; fetch only the bytes that reveal lengths."""
    if vtype in GGUF_SCALAR:
        reader.skip(GGUF_SCALAR[vtype][1])
        return
    if vtype == 8:
        _gguf_skip_string(reader)
        return
    if vtype == 9:
        etype, count = struct.unpack("<IQ", reader.read(12))
        if etype in GGUF_SCALAR:
            reader.skip(count * GGUF_SCALAR[etype][1])
        elif etype == 8:
            for left in range(count, 0, -1):
                reader.hint(left * 8)
                _gguf_skip_string(reader)
        else:
            raise FormatError(f"unknown GGUF array element type {etype}")
        return
    raise FormatError(f"unknown GGUF value type {vtype}")


def parse_gguf(reader, keep):
    """Parse GGUF v2/v3 metadata + tensor directory; return ids and layout."""
    magic = reader.read(4)
    if magic != GGUF_MAGIC:
        raise FormatError(f"bad GGUF magic {magic!r}")
    (version,) = struct.unpack("<I", reader.read(4))
    if version not in GGUF_VERSIONS:
        raise FormatError(f"unsupported GGUF version {version} "
                          f"(supported: {list(GGUF_VERSIONS)})")
    n_tensors, n_kv = struct.unpack("<QQ", reader.read(16))
    if n_kv > MAX_GGUF_KV or n_tensors > MAX_GGUF_TENSORS:
        raise FormatError(f"GGUF counts n_tensors={n_tensors} n_kv={n_kv} "
                          "are implausible")
    metadata = {}
    kept = skipped = 0
    for left in range(n_kv, 0, -1):
        reader.hint(left * 13 + n_tensors * 24)
        key = _gguf_string(reader)
        (vtype,) = struct.unpack("<I", reader.read(4))
        if keep(key):
            metadata[key] = _gguf_value(reader, vtype)
            kept += 1
        else:
            _gguf_skip_value(reader, vtype)
            skipped += 1
    tensors = []
    for left in range(n_tensors, 0, -1):
        reader.hint(left * 24)
        name = _gguf_string(reader)
        (n_dims,) = struct.unpack("<I", reader.read(4))
        if not 1 <= n_dims <= MAX_GGUF_DIMS:
            raise FormatError(f"tensor {name!r}: implausible n_dims {n_dims}")
        dims = list(struct.unpack(f"<{n_dims}Q", reader.read(8 * n_dims)))
        (ttype,) = struct.unpack("<I", reader.read(4))
        (offset,) = struct.unpack("<Q", reader.read(8))
        tensors.append({"name": name, "dims": dims, "type": ttype,
                        "type_name": GGUF_TENSOR_TYPE_NAMES.get(ttype),
                        "offset": offset})
    align = metadata.get("general.alignment", 32)
    if not isinstance(align, int) or align <= 0 or align & (align - 1):
        raise FormatError(f"general.alignment must be a positive power of "
                          f"two, got {align!r}")
    data_start = (reader.pos + align - 1) // align * align
    return {"version": version, "n_kv": n_kv, "kept": kept, "skipped": skipped,
            "metadata": metadata, "tensors": tensors,
            "tensor_count": n_tensors, "header_end": reader.pos,
            "data_start": data_start, "alignment": align,
            "skipped_bytes": reader.skipped}


def fetch_gguf(client, repo, rev, path, tree_entry=None):
    url = client.resolve_url(repo, rev, path)
    size = (tree_entry or {}).get("size")
    reader = _RangeReader(lambda a, b: client.fetch_range(url, a, b), size=size)
    doc = parse_gguf(reader, lambda key: key not in _GGUF_VOCAB_KEYS)
    if reader.size is not None and doc["data_start"] > reader.size:
        raise FormatError(f"{path}: header section ends at {doc['data_start']} "
                          f"past the {reader.size}-byte file")
    doc.update({"path": path, "file_size": reader.size,
                "read_window": [0, doc["data_start"]],
                "http": {"range_requests": reader.requests,
                         "bytes_fetched": reader.fetched,
                         "skipped_bytes": reader.skipped},
                "tree_entry": tree_entry})
    return doc


# ---------------------------------------------------------------------------
# PEFT LoRA: adapter_config + rank/target pairs from safetensors headers
# ---------------------------------------------------------------------------

def lora_pairs(tensors):
    """module -> {rank, ranks:{A,B}, consistent} from ``.lora_A/B`` shapes."""
    modules = {}
    for t in tensors:
        match = ST_TENSOR_KEY.fullmatch(t["name"])
        if not match:
            continue
        shape = t["shape"]
        side = match.group("side")
        key = "A" if side.endswith("_A") or side == "A" else "B"
        rank = None
        if key == "A" and shape:
            rank = shape[0]
        elif key == "B" and len(shape) >= 2:
            rank = shape[-1]
        entry = modules.setdefault(match.group("module"), {})
        entry[key] = rank
    out = {}
    for module, ranks in modules.items():
        a, b = ranks.get("A"), ranks.get("B")
        consistent = a is not None and b is not None and a == b
        out[module] = {"rank": a if a is not None else b,
                       "ranks": {"A": a, "B": b}, "consistent": consistent}
    return dict(sorted(out.items()))


def _pattern_rank(module, pattern_map, base):
    """Config rank/alpha for a module; PEFT pattern keys are suffixes."""
    if not isinstance(pattern_map, dict):
        return base, None
    for pattern, value in pattern_map.items():
        if module == pattern or module.endswith("." + str(pattern)):
            return value, str(pattern)
    return base, None


def lora_check(config, pairs):
    """Cross-check header-derived rank/target pairs against adapter_config."""
    r = config.get("r")
    rank_pattern = config.get("rank_pattern") or {}
    targets = config.get("target_modules")
    rows = []
    for module, info in pairs.items():
        expected, pattern = _pattern_rank(module, rank_pattern, r)
        rows.append({"module": module, "rank": info["rank"],
                     "expected": expected, "pattern": pattern,
                     "consistent_ranks": info["consistent"],
                     "ok": info["consistent"] and info["rank"] == expected})
    if isinstance(targets, list):
        matched = {row["module"] for row in rows
                   if any(row["module"] == t or row["module"].endswith("." + str(t))
                          for t in targets)}
        unmatched_config = [t for t in targets
                            if not any(m == t or m.endswith("." + str(t))
                                       for m in pairs)]
    else:
        if targets in (None, "all-linear"):
            matched = set(pairs)
        else:
            rx = re.compile(targets)
            matched = {module for module in pairs if rx.fullmatch(module)}
        unmatched_config = []
    return {
        "r": r, "lora_alpha": config.get("lora_alpha"),
        "lora_dropout": config.get("lora_dropout"),
        "target_modules": targets,
        "rank_pattern": rank_pattern or None,
        "alpha_pattern": config.get("alpha_pattern") or None,
        "modules_to_save": config.get("modules_to_save") or None,
        "use_rslora": config.get("use_rslora"), "use_dora": config.get("use_dora"),
        "module_count": len(pairs),
        "modules": rows,
        "rank_mismatches": [row for row in rows if not row["ok"]],
        "matched_targets": sorted(matched),
        "unmatched_modules": sorted(set(pairs) - matched),
        "unmatched_config_targets": unmatched_config,
    }


def fetch_lora(client, repo, rev, tree, file=None, max_header=MAX_SFT_HEADER):
    """adapter_config.json sidecar + rank/target pairs from the adapter header."""
    if file and file.endswith(".safetensors"):
        weights_path, cfg_path = file, "adapter_config.json"
    else:
        cfg_path = file or "adapter_config.json"
        weights_path = "adapter_model.safetensors"
    if cfg_path not in tree:
        raise HubError(f"{repo}@{rev}: no {cfg_path} in the tree; LoRA "
                       "inspection needs an adapter config sidecar")
    if weights_path not in tree:
        candidates = sorted(p for p in tree if p.endswith(".safetensors"))
        raise HubError(f"{repo}@{rev}: no {weights_path} in the tree "
                       f"(safetensors present: {candidates[:8]})")
    raw = client.fetch_sidecar(repo, rev, cfg_path)
    try:
        config = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise FormatError(f"{cfg_path}: JSON does not parse: {exc}") from None
    header = fetch_safetensors(client, repo, rev, weights_path,
                               tree.get(weights_path), max_header)
    pairs = lora_pairs(header["tensors"])
    return {"config_path": cfg_path, "config": config,
            "weights_path": weights_path, "header": header,
            "pairs": pairs, "check": lora_check(config, pairs)}


# ---------------------------------------------------------------------------
# chat templates: standalone + inline, unified diffs
# ---------------------------------------------------------------------------

def _templates_from_value(value, notes):
    if value is None:
        return None
    if isinstance(value, str):
        return {"chat_template": value}
    if isinstance(value, list):
        out = {}
        for i, entry in enumerate(value):
            if not isinstance(entry, dict) or "template" not in entry:
                notes.append(f"template entry {i} has no template text; ignored")
                continue
            out[str(entry.get("name") or f"template[{i}]")] = str(entry["template"])
        return out or None
    if isinstance(value, dict):
        return {str(k): str(v) for k, v in value.items() if isinstance(v, str)} or None
    notes.append(f"chat_template value of type {type(value).__name__} not understood")
    return None


def fetch_templates(client, repo, rev, tree, which="auto"):
    """Return {'standalone': {name: text}|None, 'inline': {...}|None, notes}."""
    out = {"standalone": None, "inline": None, "notes": []}
    notes = out["notes"]
    if which in ("auto", "standalone"):
        for name in ("chat_template.jinja", "chat_template.json"):
            if name not in tree:
                continue
            text = client.fetch_sidecar(repo, rev, name)
            if name.endswith(".json"):
                try:
                    doc = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise FormatError(f"{name}: JSON does not parse: {exc}") from None
                out["standalone"] = _templates_from_value(doc.get("chat_template"), notes)
            else:
                out["standalone"] = {name: text}
            break
        else:
            notes.append("no standalone chat_template.jinja / chat_template.json")
    if which in ("auto", "inline"):
        if "tokenizer_config.json" not in tree:
            notes.append("no tokenizer_config.json sidecar; inline template unknown")
        else:
            text = client.fetch_sidecar(repo, rev, "tokenizer_config.json")
            try:
                doc = json.loads(text)
            except json.JSONDecodeError as exc:
                raise FormatError(f"tokenizer_config.json: JSON does not parse: {exc}") from None
            out["inline"] = _templates_from_value(doc.get("chat_template"), notes)
            if out["inline"] is None:
                notes.append("tokenizer_config.json declares no chat_template")
    return out


def unified_diff(label_a, label_b, text_a, text_b, context=3):
    """Unified diff of two template texts; a missing side diffs against empty."""
    lines_a = text_a.splitlines() if text_a is not None else []
    lines_b = text_b.splitlines() if text_b is not None else []
    return "\n".join(difflib.unified_diff(
        lines_a, lines_b, fromfile=label_a, tofile=label_b,
        lineterm="", n=context))


def diff_templates(a, b, label_a, label_b, context=3):
    """Per-name unified diffs for standalone and inline template maps."""
    sections = {}
    for kind in ("standalone", "inline"):
        map_a, map_b = (a or {}).get(kind), (b or {}).get(kind)
        rows = {}
        names = sorted(set((map_a or {})) | set(map_b or {}))
        for name in names:
            rows[name] = {
                "present_a": map_a is not None and name in map_a,
                "present_b": map_b is not None and name in map_b,
                "diff": unified_diff(f"{label_a} {name}", f"{label_b} {name}",
                                     (map_a or {}).get(name),
                                     (map_b or {}).get(name), context),
            }
        sections[kind] = {"templates": rows,
                          "notes": ((a or {}).get("notes", [])[:1]
                                    + (b or {}).get("notes", [])[:1])}
    return sections


# ---------------------------------------------------------------------------
# JSON leaf diff + weight identity via tree ids
# ---------------------------------------------------------------------------

def _leaf_diffs(a, b, prefix=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            path = f"{prefix}.{key}" if prefix else str(key)
            out += _leaf_diffs(a.get(key), b.get(key), path)
    elif isinstance(a, list) and isinstance(b, list):
        for i in range(max(len(a), len(b))):
            out += _leaf_diffs(a[i] if i < len(a) else None,
                               b[i] if i < len(b) else None, f"{prefix}[{i}]")
    elif a != b:
        out.append({"path": prefix, "a": a, "b": b})
    return out


def _is_weight(path):
    return path.endswith(WEIGHT_SUFFIXES)


def weight_identity(tree_a, tree_b, paths=None):
    """Payload identity strictly from tree ids; never from headers or sizes."""
    if paths is None:
        paths = sorted({p for p in tree_a if _is_weight(p)}
                       | {p for p in tree_b if _is_weight(p)})
    rows = []
    for path in paths:
        entry_a, entry_b = tree_a.get(path), tree_b.get(path)
        if entry_a is not None and entry_b is not None:
            oid_a, oid_b = entry_a.get("oid"), entry_b.get("oid")
            if oid_a and oid_b and entry_a.get("oid_kind") == entry_b.get("oid_kind"):
                status = "same" if oid_a == oid_b else "different"
            else:
                status = "unknown"
            rows.append({"path": path, "status": status,
                         "oid_kind": entry_a.get("oid_kind") or entry_b.get("oid_kind"),
                         "oid_a": oid_a, "oid_b": oid_b,
                         "size_a": entry_a.get("size"), "size_b": entry_b.get("size")})
        else:
            side = entry_a is not None
            rows.append({"path": path, "status": "only-in-a" if side else "only-in-b",
                         "oid_kind": (entry_a or entry_b).get("oid_kind"),
                         "oid_a": (entry_a or {}).get("oid"),
                         "oid_b": (entry_b or {}).get("oid"),
                         "size_a": (entry_a or {}).get("size"),
                         "size_b": (entry_b or {}).get("size")})
    return rows


def compare_tree_sizes(tree_a, tree_b):
    """Small sidecars/configs that differ (text docs, not weight identity)."""
    rows = []
    for path in sorted((set(tree_a) & set(tree_b)) - {p for p in tree_a if _is_weight(p)}):
        if path in FULL_GET_SIDECARS or path.endswith(".json"):
            entry_a, entry_b = tree_a[path], tree_b[path]
            oid_a, oid_b = entry_a.get("oid"), entry_b.get("oid")
            if oid_a and oid_b:
                rows.append({"path": path,
                             "status": "same" if oid_a == oid_b else "different"})
    return rows


# ---------------------------------------------------------------------------
# report assembly
# ---------------------------------------------------------------------------

def _tree_summary(tree):
    weights = [{"path": p, "size": e.get("size"), "oid": e.get("oid"),
                "oid_kind": e.get("oid_kind")}
               for p, e in sorted(tree.items()) if _is_weight(p)]
    total = sum(w["size"] or 0 for w in weights)
    return {"entries": len(tree), "weight_files": weights,
            "weight_count": len(weights), "weight_bytes": total}


def _pick_weight_file(tree, file, kind):
    """Resolve the artifact path: explicit --file or an auto-detected default."""
    if file:
        if file not in tree:
            raise HubError(f"{file} is not in the repo tree")
        suffix = file.rsplit(".", 1)[-1]
        if suffix not in ("gguf", "safetensors") or (kind is not None and kind != suffix):
            raise HubError(f"{file}: expected a .safetensors or .gguf file matching --kind")
        return file, suffix
    ggufs = sorted(p for p in tree if p.endswith(".gguf"))
    if kind == "gguf" or (kind is None and ggufs and "model.safetensors" not in tree):
        if len(ggufs) == 1:
            return ggufs[0], "gguf"
        raise HubError(f"several GGUF files {ggufs[:8]}; pass --file")
    if "model.safetensors" in tree:
        return "model.safetensors", "safetensors"
    shards = sorted(p for p in tree if p.endswith(".safetensors"))
    if len(shards) == 1:
        return shards[0], "safetensors"
    if shards:
        raise HubError(f"sharded safetensors ({len(shards)} files, first: "
                       f"{shards[0]}); pass --file")
    raise HubError("no weight artifact in the tree; pass --file or --kind template")


def cmd_inspect(client, repo, rev, kind=None, file=None, template="auto",
                max_header=MAX_SFT_HEADER):
    tree = client.tree(repo, rev)
    report = {"schema": SCHEMA, "command": "inspect", "repo": repo, "rev": rev,
              "tree": _tree_summary(tree), "notes": []}
    if kind == "template":
        report["chat_template"] = fetch_templates(client, repo, rev, tree, template)
        report["http"] = client.receipt()
        return report
    adapter = kind == "lora" or (kind is None and file is None and "adapter_config.json" in tree)
    if not adapter:
        path, resolved_kind = _pick_weight_file(tree, file, kind)
        if resolved_kind == "gguf":
            report["artifact"] = {"kind": "gguf", "path": path}
            report["gguf"] = fetch_gguf(client, repo, rev, path, tree.get(path))
        else:
            report["artifact"] = {"kind": "safetensors", "path": path}
            header = fetch_safetensors(client, repo, rev, path,
                                       tree.get(path), max_header)
            header["tree_entry"] = None  # receipt lean; the oid lives in tree
            report["safetensors"] = header
    if adapter:
        report["lora"] = fetch_lora(client, repo, rev, tree, file=file, max_header=max_header)
    report["chat_template"] = fetch_templates(client, repo, rev, tree, template)
    report["http"] = client.receipt()
    return report


def cmd_diff(client, repo_a, rev_a, repo_b, rev_b, kind=None, file=None,
             template="auto", context=3, max_header=MAX_SFT_HEADER):
    tree_a = client.tree(repo_a, rev_a)
    tree_b = client.tree(repo_b, rev_b)
    label_a, label_b = f"{repo_a}@{rev_a}", f"{repo_b}@{rev_b}"
    report = {"schema": SCHEMA, "command": "diff",
              "a": {"repo": repo_a, "rev": rev_a},
              "b": {"repo": repo_b, "rev": rev_b},
              "notes": []}
    if kind in ("safetensors", "gguf") and not file:
        raise HubError(f"diff --kind {kind} needs --file "
                       "(weight identity needs the path on both sides)")
    if kind != "template":
        paths = [file] if file else None
        report["payload_identity"] = weight_identity(tree_a, tree_b, paths)
        report["sidecar_identity"] = compare_tree_sizes(tree_a, tree_b)
    if file:
        if file not in tree_a or file not in tree_b:
            raise HubError(f"{file} must exist on both sides to be diffed")
        if file.endswith(".gguf"):
            ga = fetch_gguf(client, repo_a, rev_a, file, tree_a.get(file))
            gb = fetch_gguf(client, repo_b, rev_b, file, tree_b.get(file))
            report["gguf"] = {
                "metadata_diff": _leaf_diffs(ga["metadata"], gb["metadata"]),
                "kept_a": ga["kept"], "kept_b": gb["kept"],
                "tensor_dir": _diff_tensor_dirs(ga["tensors"], gb["tensors"]),
                "data_start": [ga["data_start"], gb["data_start"]],
            }
        elif file.endswith(".safetensors"):
            ha = fetch_safetensors(client, repo_a, rev_a, file, tree_a.get(file), max_header)
            hb = fetch_safetensors(client, repo_b, rev_b, file, tree_b.get(file), max_header)
            report["safetensors"] = {
                "header_diff": _diff_st_headers(ha, hb),
                "tensor_count": [ha["tensor_count"], hb["tensor_count"]],
                "metadata_diff": _leaf_diffs(ha["metadata"] or {}, hb["metadata"] or {}),
            }
        else:
            raise HubError(f"--file {file}: diff supports .safetensors/.gguf "
                           "(templates diff automatically)")
    elif kind in (None, "lora") and ("adapter_config.json" in tree_a
                                     or "adapter_config.json" in tree_b):
        report["lora"] = _diff_lora(client, repo_a, rev_a, tree_a,
                                    repo_b, rev_b, tree_b, max_header)
    if kind in (None, "template", "safetensors", "gguf"):
        ta = fetch_templates(client, repo_a, rev_a, tree_a, template)
        tb = fetch_templates(client, repo_b, rev_b, tree_b, template)
        report["chat_template"] = diff_templates(ta, tb, label_a, label_b, context)
    report["http"] = client.receipt()
    return report


def _diff_st_headers(a, b):
    ta = {t["name"]: t for t in a["tensors"]}
    tb = {t["name"]: t for t in b["tensors"]}
    fields = ("dtype", "shape", "begin", "end")
    changed = []
    for name in sorted(set(ta) & set(tb)):
        deltas = {f: [ta[name][f], tb[name][f]] for f in fields if ta[name][f] != tb[name][f]}
        if deltas:
            changed.append({"name": name, "fields": deltas})
    return {"added": sorted(set(tb) - set(ta)), "removed": sorted(set(ta) - set(tb)),
            "changed": changed, "headers_equal": not changed
            and set(ta) == set(tb)}


def _diff_tensor_dirs(a, b):
    ta = {t["name"]: t for t in a}
    tb = {t["name"]: t for t in b}
    changed = []
    for name in sorted(set(ta) & set(tb)):
        deltas = {}
        for f in ("dims", "type", "offset"):
            if ta[name][f] != tb[name][f]:
                deltas[f] = [ta[name][f], tb[name][f]]
        if deltas:
            changed.append({"name": name, "fields": deltas})
    return {"added": sorted(set(tb) - set(ta)), "removed": sorted(set(ta) - set(tb)),
            "changed": changed}


def _diff_lora(client, repo_a, rev_a, tree_a, repo_b, rev_b, tree_b, max_header):
    out = {}
    configs = {}
    for side, repo, rev, tree in (("a", repo_a, rev_a, tree_a),
                                  ("b", repo_b, rev_b, tree_b)):
        if "adapter_config.json" not in tree:
            configs[side] = None
            out[f"config_{side}"] = None
            continue
        raw = client.fetch_sidecar(repo, rev, "adapter_config.json")
        try:
            configs[side] = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise FormatError(f"adapter_config.json@{side}: does not parse: {exc}") from None
    if configs["a"] is not None and configs["b"] is not None:
        out["config_diff"] = _leaf_diffs(configs["a"], configs["b"])
    pairs = {}
    for side, repo, rev, tree in (("a", repo_a, rev_a, tree_a),
                                  ("b", repo_b, rev_b, tree_b)):
        path = "adapter_model.safetensors"
        if path not in tree:
            continue
        header = fetch_safetensors(client, repo, rev, path, tree.get(path), max_header)
        pairs[side] = lora_pairs(header["tensors"])
    if "a" in pairs and "b" in pairs:
        names_a, names_b = set(pairs["a"]), set(pairs["b"])
        rank_changes = []
        for module in sorted(names_a & names_b):
            if pairs["a"][module]["rank"] != pairs["b"][module]["rank"]:
                rank_changes.append({"module": module,
                                     "rank": [pairs["a"][module]["rank"],
                                              pairs["b"][module]["rank"]]})
        out["modules"] = {"added": sorted(names_b - names_a),
                          "removed": sorted(names_a - names_b),
                          "rank_changed": rank_changes}
    return out


# ---------------------------------------------------------------------------
# text rendering
# ---------------------------------------------------------------------------

def _fmt_bytes(n):
    if n is None:
        return "?"
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024


def _render_identity(rows, limit=100):
    lines = []
    glyph = {"same": "=", "different": "!=", "unknown": "?",
             "only-in-a": "<", "only-in-b": ">"}
    for row in rows[:limit]:
        oid = row.get("oid_a") or row.get("oid_b") or "-"
        detail = f"{row['oid_kind']} {str(oid)[:12]}" if row["status"] in ("same", "different") and row["oid_kind"] else "no tree id"
        lines.append(f"  {glyph[row['status']]} {row['path']}  "
                     f"[{row['status']}] {detail}")
    if len(rows) > limit:
        lines.append(f"  … {len(rows) - limit} more")
    return lines


def _render_inspect(report):
    lines = [f"tensor-xray {report['command']} {report['repo']}@{report['rev']}",
             f"  tree: {report['tree']['entries']} entries, "
             f"{report['tree']['weight_count']} weight files, "
             f"{_fmt_bytes(report['tree']['weight_bytes'])} of weights"]
    header = report.get("safetensors")
    if header:
        lines.append(f"  safetensors {header['path']} "
                     f"({_fmt_bytes(header['file_size'])}, header "
                     f"{_fmt_bytes(header['header_len'])})")
        lines.append(f"    tensors: {header['tensor_count']}; fetched only "
                     f"{_fmt_bytes(header['header_len'] + 8)} (payload bytes "
                     f"read: 0, window {header['read_window']})")
        for t in header["tensors"][:12]:
            lines.append(f"      {t['name']} {t['dtype']} {t['shape']} "
                         f"bytes {t['begin']}..{t['end']}")
        if header["tensor_count"] > 12:
            lines.append(f"      … {header['tensor_count'] - 12} more")
        for note in header["anomalies"][:8]:
            lines.append(f"    anomaly: {note}")
    gguf = report.get("gguf")
    if gguf:
        lines.append(f"  gguf v{gguf['version']} {gguf['path']} "
                     f"({_fmt_bytes(gguf['file_size'])})")
        lines.append(f"    metadata: {gguf['kept']} kept, {gguf['skipped']} omitted; "
                     f"tensors: {gguf['tensor_count']}")
        lines.append(f"    header reads: {gguf['http']['range_requests']} "
                     f"requests, {_fmt_bytes(gguf['http']['bytes_fetched'])}, "
                     f"data starts at {gguf['data_start']} (payload bytes read: 0)")
        for key, value in list(gguf["metadata"].items())[:10]:
            shown = value if not isinstance(value, list) else f"[{len(value)} items]"
            lines.append(f"      {key} = {shown}")
        for t in gguf["tensors"][:12]:
            lines.append(f"      {t['name']} {t['type_name'] or t['type']} "
                         f"{t['dims']} @+{t['offset']}")
        if gguf["tensor_count"] > 12:
            lines.append(f"      … {gguf['tensor_count'] - 12} more")
    lora = report.get("lora")
    if lora:
        check = lora["check"]
        lines.append(f"  lora {lora['weights_path']} (config {lora['config_path']})")
        lines.append(f"    r={check['r']} alpha={check['lora_alpha']} "
                     f"targets={check['target_modules']} "
                     f"modules={check['module_count']}")
        for row in check["rank_mismatches"][:8]:
            lines.append(f"    rank mismatch: {row['module']} header "
                         f"{row['rank']} vs config {row['expected']}")
        if check["unmatched_modules"]:
            lines.append(f"    modules outside target_modules: "
                         f"{check['unmatched_modules'][:8]}")
    template = report.get("chat_template") or {}
    for kind in ("standalone", "inline"):
        templates = template.get(kind)
        if templates:
            for name, text in templates.items():
                lines.append(f"  template[{kind}] {name}: "
                             f"{len(text.splitlines())} lines")
    for note in report.get("notes", []):
        lines.append(f"  note: {note}")
    http = report["http"]
    lines.append(f"  http: {http['requests']} requests, "
                 f"{http['range_requests']} ranged "
                 f"({_fmt_bytes(http['bytes_fetched'])}), full GETs: "
                 f"{http['full_gets'] or 'none'}, max byte fetched: "
                 f"{http['max_range_end_exclusive'] - 1 if http['range_requests'] else '-'}")
    return "\n".join(lines)


def _render_diff(report):
    label_a = f"{report['a']['repo']}@{report['a']['rev']}"
    label_b = f"{report['b']['repo']}@{report['b']['rev']}"
    lines = [f"tensor-xray diff {label_a} <-> {label_b}"]
    identity = report.get("payload_identity") or []
    if identity:
        lines.append(f"  weight identity (tree ids only; equal headers never "
                     f"imply equal payloads): {len(identity)} file(s)")
        lines += _render_identity(identity)
    for row in report.get("sidecar_identity") or []:
        lines.append(f"  {row['path']}: {row['status']}")
    st = report.get("safetensors")
    if st:
        d = st["header_diff"]
        lines.append(f"  safetensors --file: tensors {st['tensor_count'][0]} -> "
                     f"{st['tensor_count'][1]}, added {len(d['added'])}, "
                     f"removed {len(d['removed'])}, changed {len(d['changed'])}")
        for row in d["changed"][:10]:
            lines.append(f"    {row['name']}: {row['fields']}")
        if st.get("metadata_diff"):
            lines.append(f"    metadata diffs: {len(st['metadata_diff'])}")
            for row in st["metadata_diff"][:10]:
                lines.append(f"      {row['path']}: {row['a']!r} -> {row['b']!r}")
    gguf = report.get("gguf")
    if gguf:
        td = gguf["tensor_dir"]
        lines.append(f"  gguf --file: metadata diffs {len(gguf['metadata_diff'])}, "
                     f"tensor dir added {len(td['added'])}, removed "
                     f"{len(td['removed'])}, changed {len(td['changed'])}")
        for row in gguf["metadata_diff"][:10]:
            lines.append(f"    {row['path']}: {row['a']!r} -> {row['b']!r}")
    lora = report.get("lora")
    if lora:
        if lora.get("config_diff") is not None:
            lines.append(f"  adapter_config diffs: {len(lora['config_diff'])}")
            for row in lora["config_diff"][:10]:
                lines.append(f"    {row['path']}: {row['a']!r} -> {row['b']!r}")
        modules = lora.get("modules") or {}
        if modules:
            lines.append(f"  lora modules: added {len(modules['added'])}, "
                         f"removed {len(modules['removed'])}, rank changed "
                         f"{len(modules['rank_changed'])}")
            for row in modules["rank_changed"][:10]:
                lines.append(f"    {row['module']}: rank {row['rank'][0]} -> "
                             f"{row['rank'][1]}")
    template = report.get("chat_template") or {}
    for kind in ("standalone", "inline"):
        section = template.get(kind) or {}
        for name, row in (section.get("templates") or {}).items():
            if row["diff"]:
                lines.append(f"  --- template[{kind}] {name} "
                             f"(a={row['present_a']} b={row['present_b']})")
                lines.extend(f"  {line}" for line in row["diff"].splitlines())
    for note in report.get("notes", []):
        lines.append(f"  note: {note}")
    http = report["http"]
    lines.append(f"  http: {http['requests']} requests, "
                 f"{http['range_requests']} ranged "
                 f"({_fmt_bytes(http['bytes_fetched'])}), full GETs: "
                 f"{http['full_gets'] or 'none'}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_spec(spec):
    """``owner/name`` or ``owner/name@rev`` -> (repo, rev-or-None)."""
    repo, _, rev = spec.partition("@")
    if repo.count("/") != 1 or any(part in (".", "..") or not re.fullmatch(r"[A-Za-z0-9_.-]+", part)
                                   for part in repo.split("/")):
        raise TensorXrayError(f"repo must look like OWNER/NAME, got {spec!r}")
    return repo, rev or None


def _common_args(parser):
    parser.add_argument("--api", default=DEFAULT_API,
                        help=f"Hub API base (default {DEFAULT_API})")
    parser.add_argument("--token", default=None,
                        help="bearer token; default $HF_TOKEN / "
                             "$HUGGING_FACE_HUB_TOKEN (sent only to the API host)")
    parser.add_argument("--timeout", type=float, default=30,
                        help="per-request timeout seconds")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--kind", choices=("auto", "safetensors", "gguf",
                                           "lora", "template"), default=None,
                        help="artifact to inspect (default: auto-detect)")
    parser.add_argument("--file", default=None,
                        help="repo-relative artifact path (weights file, or "
                             "adapter_config.json for LoRA)")
    parser.add_argument("--template", choices=("auto", "standalone", "inline"),
                        default="auto")


def _build_parser():
    parser = argparse.ArgumentParser(
        prog="selfforge.tensor_xray",
        description="Inspect/diff HF repo revisions over strict HTTP Range "
                    "reads: safetensors headers, GGUF v2/v3 metadata+tensor "
                    "directory, PEFT LoRA pairs, chat templates. Weight "
                    "payloads are never fetched; weight identity comes from "
                    "tree ids only.",
        epilog="examples:\n"
               "  python -m selfforge.tensor_xray inspect OWNER/REPO --file model-00001-of-00002.safetensors\n"
               "  python -m selfforge.tensor_xray inspect OWNER/REPO --kind lora\n"
               "  python -m selfforge.tensor_xray diff OWNER/REPO@v1 OWNER/REPO@v2\n",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="inspect one repo@rev")
    p_inspect.add_argument("repo", help="OWNER/NAME[@rev]")
    _common_args(p_inspect)

    p_diff = sub.add_parser("diff", help="diff two repo@rev snapshots (headers/templates/tree ids)")
    p_diff.add_argument("spec_a", help="OWNER/NAME[@rev]")
    p_diff.add_argument("spec_b", help="OWNER/NAME[@rev]")
    _common_args(p_diff)
    p_diff.add_argument("--context", type=int, default=3,
                        help="unified-diff context lines")

    p_dw = sub.add_parser("diff-weights", help="pure-NumPy byte-range tensor diff and spectral surgery forensics")
    p_dw.add_argument("spec_a", help="OWNER/NAME[@rev] or local .safetensors/dir")
    p_dw.add_argument("spec_b", help="OWNER/NAME[@rev] or local .safetensors/dir")
    _common_args(p_dw)
    p_dw.add_argument("--tensors", action="append", default=None,
                      help="repeatable glob pattern selecting tensors to fetch and diff")
    p_dw.add_argument("--max-anchors", type=int, default=6,
                      help="maximum number of tensors to sample (default 6)")
    p_dw.add_argument("--max-tensor-bytes", type=int, default=32 << 20,
                      help="per-tensor byte cap (default 32 MiB)")
    p_dw.add_argument("--max-total-bytes", type=int, default=128 << 20,
                      help="per-side total byte cap (default 128 MiB)")
    p_dw.add_argument("--max-rows", type=int, default=None,
                      help="optional leading-dimension row cap for byte-range slicing")
    p_dw.add_argument("--no-svd", action="store_true",
                      help="skip spectral SVD and surgery operator decomposition")

    p_ls = sub.add_parser("lora-svd", help="exact thin-QR PEFT LoRA singular spectra over byte ranges")
    p_ls.add_argument("target", help="OWNER/NAME[@rev] or local adapter dir/.safetensors")
    _common_args(p_ls)
    p_ls.add_argument("--tensors", action="append", default=None,
                      help="repeatable glob pattern selecting LoRA modules")
    p_ls.add_argument("--max-modules", type=int, default=64,
                      help="maximum number of LoRA modules to audit (default 64)")
    p_ls.add_argument("--max-tensor-bytes", type=int, default=32 << 20,
                      help="per-tensor byte cap (default 32 MiB)")
    p_ls.add_argument("--max-total-bytes", type=int, default=128 << 20,
                      help="total byte cap (default 128 MiB)")
    return parser


def main(argv=None):
    parser = _build_parser()
    args = parser.parse_args(argv)
    client = HubClient(api=args.api, token=args.token or (_env_token() if args.api == DEFAULT_API else None),
                       timeout=args.timeout)
    if args.kind == "auto":
        args.kind = None
    try:
        if args.command == "inspect":
            repo, rev = parse_spec(args.repo)
            report = cmd_inspect(client, repo, rev or "main", kind=args.kind,
                                 file=args.file, template=args.template)
        elif args.command == "diff":
            repo_a, rev_a = parse_spec(args.spec_a)
            repo_b, rev_b = parse_spec(args.spec_b)
            report = cmd_diff(client, repo_a, rev_a or "main",
                              repo_b, rev_b or "main", kind=args.kind,
                              file=args.file, template=args.template,
                              context=args.context)
        elif args.command == "diff-weights":
            from . import tensor_xray_diff as txd
            report = txd.cmd_diff_weights(
                client, args.spec_a, args.spec_b,
                file=args.file, patterns=args.tensors,
                max_anchors=args.max_anchors,
                max_tensor_bytes=args.max_tensor_bytes,
                max_total_bytes=args.max_total_bytes,
                max_rows=args.max_rows,
                compute_svd=not args.no_svd,
                compute_surgery=not args.no_svd,
            )
        else:
            from . import tensor_xray_diff as txd
            report = txd.cmd_lora_svd(
                client, args.target,
                file=args.file, patterns=args.tensors,
                max_modules=args.max_modules,
                max_tensor_bytes=args.max_tensor_bytes,
                max_total_bytes=args.max_total_bytes,
            )
    except (TensorXrayError, http.client.HTTPException, OSError, ValueError) as exc:
        print(f"tensor-xray: {exc}", file=sys.stderr)
        return 1
    if args.format == "json":
        print(json.dumps(report, indent=2, default=str))
    elif report["command"] == "inspect":
        print(_render_inspect(report))
    elif report["command"] == "diff":
        print(_render_diff(report))
    else:
        from . import tensor_xray_diff as txd
        print(txd.render_diff_weights(report) if report["command"] == "diff-weights"
              else txd.render_lora_svd(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
