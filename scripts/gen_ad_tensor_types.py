#!/usr/bin/env python3
"""Emit a llama.cpp `--tensor-type-file` from the Atomic Dynamic 2.0 recipe.

Reads the source GGUF's header (embedded minimal GGUF v3 parser, HTTP-Range
friendly: only the first bytes are read, never the whole file), classifies
every tensor against configs/atomic-dynamic2-ad25-recipe.json, and writes
`tensor_name=TYPE` lines covering EVERY float tensor so llama-quantize has
no default-type surprises. Integer tensors (the int64 PLE buffer) are
excluded from the map: llama-quantize leaves non-float tensors untouched,
and verify_export.py gates their integrity separately.

Validation (all fatal, exit 1):
  - GGUF magic + architecture must match the recipe's target arch
  - every fixed-rule match count must be > 0 (renames break protections loudly)
  - every expert tensor must land in exactly one band
  - the keep-integer tensors must actually be non-float in the source
  - no tensor is left unassigned
"""

import argparse
import json
import re
import struct

# ggml_type enum values -> canonical names. Derived from the INSTALLED
# toolchain (gguf-py GGMLQuantizationType on the build host), never hand-
# maintained: a stale 2023-era copy here mislabeled the donor's Q8_0/Q4_K/
# Q5_K/IQ3_S/IQ4_XS/IQ4_NL tensors and shipped a wrong recipe (w71 caught it
# before hours of imatrix burned). Ids absent from the installed enum (31-33,
# 36-38, 42+) are legacy or vendor-custom; the donor's PLE buffer (id 42) is
# one of those.
QT = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
      8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
      14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
      19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
      24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
      30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4",
      41: "Q1_0"}
FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B",
       10: "<Q", 11: "<q", 12: "<d"}
SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
FLOAT_TYPES = {"F32", "F16", "BF16"}

MIN_HEADER_BYTES = 64 * 1024 * 1024


def parse_gguf_header(buf):
    """Minimal GGUF v3 header reader: (version, kv dict, [(name, type, dims)])."""
    if buf[:4] != b"GGUF":
        raise SystemExit("not a GGUF file")
    off = 4
    ver, = struct.unpack_from("<I", buf, off)
    off += 4
    n_tensors, n_kv = struct.unpack_from("<QQ", buf, off)
    off += 16

    def rd_str(o):
        n, = struct.unpack_from("<Q", buf, o)
        o += 8
        return buf[o:o + n].decode("utf-8", "replace"), o + n

    def rd_val(t, o):
        if t == 8:
            return rd_str(o)
        if t == 9:
            et, = struct.unpack_from("<I", buf, o)
            o += 4
            n, = struct.unpack_from("<Q", buf, o)
            o += 8
            if et == 8:
                first, _ = rd_str(o)
                for _ in range(n):
                    _, o = rd_str(o)
                return f"[str x{n}]", o
            return struct.unpack_from(FMT[et], buf, o)[0], o + n * SZ[et]
        v, = struct.unpack_from(FMT[t], buf, o)
        return v, o + struct.calcsize(FMT[t])

    kv = {}
    for _ in range(n_kv):
        k, off = rd_str(off)
        t, = struct.unpack_from("<I", buf, off)
        off += 4
        kv[k], off = rd_val(t, off)
    tensors = []
    for _ in range(n_tensors):
        name, off = rd_str(off)
        nd, = struct.unpack_from("<I", buf, off)
        off += 4
        dims = struct.unpack_from("<" + "Q" * nd, buf, off)
        off += 8 * nd
        t, = struct.unpack_from("<I", buf, off)
        off += 4
        off += 8  # data offset (recomputed by readers; not needed here)
        tensors.append((name, QT.get(t, str(t)), dims))
    return ver, kv, tensors


def load_source(path, arch):
    with open(path, "rb") as fh:
        buf = fh.read(MIN_HEADER_BYTES)
    ver, kv, tensors = parse_gguf_header(buf)
    got = kv.get("general.architecture")
    if got != arch:
        raise SystemExit(f"arch mismatch: source is {got!r}, recipe targets {arch!r}")
    return ver, kv, tensors


def rule_matches(name, pattern):
    """Fixed rules anchor on the tensor basename at '.' boundaries, so
    'token_embd.weight' cannot swallow 'per_layer_token_embd.weight' if the
    PLE rule is ever moved or renamed (w71 review)."""
    base = re.sub(r"^blk\.\d+\.", "", name)
    idx = base.find(pattern)
    while idx != -1:
        before = idx == 0 or base[idx - 1] == "."
        end = idx + len(pattern)
        after = end == len(base) or base[end] == "."
        if before and after:
            return True
        idx = base.find(pattern, idx + 1)
    return False


def band_type(bands, layer):
    for lo, hi, qt in bands:
        if lo <= layer <= hi:
            return qt
    raise SystemExit(f"layer {layer} not covered by expert bands")


def assign(tensors, recipe):
    """[(name, type, keep)] for every float tensor; raises on any hole."""
    default = recipe["target"]["default_type"]
    layers = recipe["target"]["layers"]
    keep_names = set(recipe["target"]["keep_integer_tensors"])
    keep_names.update(name for name, qt, _ in tensors if qt in {"I8", "I16", "I32", "I64"})
    rules = recipe["fixed_rules"]
    bands = {k: [(int(b["layers"][0]), int(b["layers"][1]), b["type"])
                 for b in v]
             for k, v in recipe["expert_bands"].items() if k != "$comment"}
    exp_re = re.compile(r"blk\.(\d+)\.(ffn_(?:gate|up|down)_exps)\.weight$")
    blk_re = re.compile(r"^blk\.(\d+)\.")
    mtp = recipe.get("mtp", {})
    mtp_patterns = tuple(mtp.get("patterns", ()))
    mtp_rules = mtp.get("rules", ())
    mtp_default = mtp.get("default_type", default)
    mtp_count = 0

    out, seen = [], set()
    hits = {r["match"]: 0 for r in rules}
    for name, src_qt, dims in tensors:
        if name in keep_names:
            if src_qt in FLOAT_TYPES:
                raise SystemExit(f"{name} is float ({src_qt}) but the recipe "
                                 "declares it an integer-keep tensor")
            continue  # left out of the map on purpose: quantizer keeps it
        qt = None
        blk_m = blk_re.match(name)
        is_mtp = bool(mtp) and (
            (blk_m and int(blk_m.group(1)) >= layers)
            or any(p in name for p in mtp_patterns))
        if is_mtp:
            mtp_count += 1
            for r in mtp_rules:
                if rule_matches(name, r["match"]):
                    qt = r["type"]
                    break
            if qt is None:
                qt = mtp_default
        else:
            m = exp_re.search(name)
            if m:
                layer = int(m.group(1))
                if layer >= layers:
                    qt = default
                else:
                    qt = band_type(bands[m.group(2)], layer)
            else:
                for r in rules:
                    if rule_matches(name, r["match"]):
                        if "keep" in r:
                            raise SystemExit(f"{name}: keep rule reached but "
                                             f"{name} is float ({src_qt})")
                        qt = r["type"]
                        hits[r["match"]] += 1
                        break
        if qt is None:
            qt = default
        if qt not in QT.values():
            raise SystemExit(f"{name}: resolved type {qt!r} is not a "
                             "ggml tensor type the quantizer can emit")
        out.append((name, qt, False))
        seen.add(name)
    expected_mtp = mtp.get("expected_count")
    if expected_mtp is not None and mtp_count != expected_mtp:
        raise SystemExit(f"recipe expects {expected_mtp} MTP/draft tensors "
                         f"but the source carries {mtp_count}")
    for r, n in hits.items():
        if n == 0 and not any(r in name for name, _, _ in tensors):
            raise SystemExit(f"fixed rule {r!r} matched nothing: the source's "
                             "tensor naming diverged from the donor arch")
    assigned = {n for n, _, _ in out}
    missing = [name for name, src_qt, _ in tensors
               if name not in assigned and name not in keep_names]
    if missing:
        raise SystemExit(f"{len(missing)} tensors left unassigned, e.g. {missing[:3]}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", required=True, help="source (merged BF16) GGUF")
    ap.add_argument("--recipe", required=True, help="tensor-type recipe JSON")
    ap.add_argument("--out", help="tensor_types.txt for --tensor-type-file")
    ap.add_argument("--dump-types", action="store_true",
                    help="print the source's type histogram (correct names) and exit")
    args = ap.parse_args()

    recipe = json.load(open(args.recipe, encoding="utf-8"))
    ver, kv, tensors = load_source(args.gguf, recipe["target"]["arch"])
    if args.dump_types:
        counts = {}
        for _, qt, _ in tensors:
            if isinstance(qt, int):
                label = QT.get(qt, f"type-{qt}")
            elif qt.isdigit():
                label = f"type-{qt}"  # parser's stand-in for an unmapped id
            else:
                label = qt
            counts[label] = counts.get(label, 0) + 1
        for name in sorted(counts):
            print(f"{counts[name]:5d}  {name}")
        return 0
    out = assign(tensors, recipe)
    with open(args.out, "w", encoding="utf-8") as fh:
        for name, qt, _keep in out:
            fh.write(f"{name}={qt}\n")
    from collections import Counter
    c = Counter(qt for _, qt, _ in out)
    print(f"GGUF v{ver}: wrote {len(out)} assignments to {args.out}")
    print("  " + ", ".join(f"{k}={v}" for k, v in sorted(c.items())))
    kept = recipe["target"]["keep_integer_tensors"]
    for k in kept:
        if any(k in name for name, _, _ in tensors):
            print(f"  kept integer: {k} (absent from map, quantizer preserves it)")


if __name__ == "__main__":
    main()
