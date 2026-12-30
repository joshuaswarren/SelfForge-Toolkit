#!/usr/bin/env python3
"""UD-PLUS GGUF tensor swapper (Workbook #171c).

Port of mahdisml/Qwen4-35B-A3B-UD-PLUS-GGUF's udplus_swapper.py @ f0e70e19
(Apache-2.0 per the model card) with two additions for fast ABBA tensor
ablations (target: <60s IQ4_XS->Q8_0 swaps on the M6):

  * `inspect` subcommand: per-shard tensor census (kind x type x bytes)
    so the swap plan is visible without loading the model.
  * provenance KV stamp: rewritten shards carry `udplus.swap.*` metadata
    (donor/base shard names, rules, tensor count, UTC) so a quantized
    ablation artifact can always be traced back to its recipe.

Copy selected tensors (raw quantized bytes) from donor GGUF shards into base GGUF shards,
WITHOUT merging. Original files are only ever opened read-only; everything is written to --out-dir.
Only base shards that contain selected tensors are rewritten; shards you don't pass are
hard-linked (or copied) unchanged into the output dir so it loads as-is.

Tensor groups (ALL default to false; turn on only what you want: --swap-output, --swap-exps true, ...;
each takes true/false; hyphen or underscore spelling both work; bare flag = true):
  --swap-token-embd      token_embd.weight                        (default false)
  --swap-output          output.weight                            (default false)
  --swap-shexp-gate/up/down   blk.*.ffn_{gate,up,down}_shexp.weight  (default false)
  --swap-shexp           shortcut for the three shexp flags (individual flags override it)
  --swap-exps-gate/up/down    blk.*.ffn_{gate,up,down}_exps.weight   (default false)
  --swap-exps            shortcut for the three exps flags (individual flags override it)
  --swap-shexp-gate-inp  blk.*.ffn_gate_inp_shexp.weight          (default false)
  --swap-attn-qkv-gate   blk.*.attn_qkv_gate.weight               (default false)
  --swap-attn-qkv        blk.*.attn_qkv.weight                    (default false)
  --swap-attn-gate       blk.*.attn_gate.weight                   (default false)
  --extra GLOB ...       any additional tensor-name globs
  --layers SPEC          restrict blk.N.* swaps to these layers:  "4-36:4" = 4,8,...,36 ; "0-19,30"

Example (only layers 4,8,..,36; attention + shared experts + experts; nothing else):
  python udplus_swapper.py --base A-00001-of-00002.gguf A-00002-of-00002.gguf \
      --donor B-00001-of-00002.gguf B-00002-of-00002.gguf --out-dir out/ \
      --swap-shexp true --swap-exps true --swap-attn-qkv-gate true \
      --layers 4-36:4 --dry-run --list

Rules (several at once, each with its own tensors and layers) - use INSTEAD of the flags above:
  --rule "tensors=token_embd,output"
  --rule "layers=0,1,38,39 tensors=attn_qkv_gate,shexp,exps"
  --rule "layers=3-35:4 tensors=attn_qkv_gate"
  tensors= takes group names (token_embd, output, shexp, shexp_gate/up/down, shexp_gate_inp,
  exps, exps_gate/up/down, attn_qkv_gate, attn_qkv, attn_gate) and/or raw globs (blk.*.foo.weight).
  layers= is optional (omitted = all layers).

Requires:  pip install gguf

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0
"""
import argparse
import datetime
import fnmatch
import json
import os
import re
import shutil
import sys
import time

import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType, Keys

try:
    from tqdm import tqdm
except ImportError:                       # tqdm is cosmetic only
    class tqdm:                           # noqa: D101
        def __init__(self, iterable=None, **k):
            self._it = iterable

        def __iter__(self):
            return iter(self._it if self._it is not None else [])

        def update(self, n=1):
            pass

        def close(self):
            pass

SOURCE_REPO = "mahdisml/Qwen4-35B-A3B-UD-PLUS-GGUF@f0e70e19"
PROV_PREFIX = "udplus.swap"

SHARD_RE = re.compile(r"^(?P<prefix>.*)-(?P<no>\d{5})-of-(?P<count>\d{5})\.gguf$", re.IGNORECASE)
LAYER_RE = re.compile(r"^blk\.(\d+)\.")

# (flag name, glob patterns, default, group)
SWAP_FLAGS = [
    ("token_embd",     ["token_embd.weight"],               False,  None),
    ("output",         ["output.weight"],                   False,  None),
    ("shexp_gate",     ["blk.*.ffn_gate_shexp.weight"],     False,  "shexp"),
    ("shexp_up",       ["blk.*.ffn_up_shexp.weight"],       False,  "shexp"),
    ("shexp_down",     ["blk.*.ffn_down_shexp.weight"],     False,  "shexp"),
    ("shexp_gate_inp", ["blk.*.ffn_gate_inp_shexp.weight"], False, None),
    ("exps_gate",      ["blk.*.ffn_gate_exps.weight"],      False, "exps"),
    ("exps_up",        ["blk.*.ffn_up_exps.weight"],        False, "exps"),
    ("exps_down",      ["blk.*.ffn_down_exps.weight"],      False, "exps"),
    ("attn_qkv_gate",  ["blk.*.attn_qkv_gate.weight"],      False, None),
    ("attn_qkv",       ["blk.*.attn_qkv.weight"],           False, None),
    ("attn_gate",      ["blk.*.attn_gate.weight"],          False, None),
]
GROUPS = ["shexp", "exps"]


# --------------------------------------------------------------------------- args
def bool_arg(v):
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("1", "true", "t", "yes", "y", "on"):
        return True
    if s in ("0", "false", "f", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected true/false, got '{v}'")


def parse_layers(s):
    """'4-36:4' -> 4,8,...,36 ; '0-19,30' ; '3,7,11' ; '3-47:4'"""
    out = set()
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        step = 1
        if ":" in part:
            part, st = part.split(":", 1)
            step = int(st)
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1, step))
        else:
            out.add(int(part))
    return out


def _group_table():
    t = {name: list(p) for name, p, _d, _g in SWAP_FLAGS}
    for g in GROUPS:
        t[g] = [pat for _n, p, _d, grp in SWAP_FLAGS if grp == g for pat in p]
    return t


TENSOR_GROUPS = _group_table()


def parse_rule(spec, idx):
    """'layers=0,1,38,39 tensors=attn_qkv_gate,shexp,exps' -> (label, patterns, layers|None)"""
    layers, pats = None, []
    for tok in re.split(r"[;\s]+", spec.strip()):
        if not tok:
            continue
        if "=" not in tok:
            sys.exit(f"[!] rule {idx}: expected key=value, got '{tok}' (keys: layers, tensors)")
        k, v = tok.split("=", 1)
        k = k.strip().lower()
        if k == "layers":
            layers = parse_layers(v)
        elif k == "tensors":
            for item in v.split(","):
                item = item.strip()
                if not item:
                    continue
                key = item.replace("-", "_").lower()
                if key in TENSOR_GROUPS:
                    pats += TENSOR_GROUPS[key]
                elif "." in item or "*" in item:
                    pats.append(item)
                else:
                    sys.exit(f"[!] rule {idx}: unknown tensor group '{item}'. Known: "
                             f"{', '.join(sorted(TENSOR_GROUPS))} (or give a glob like blk.*.foo.weight)")
        else:
            sys.exit(f"[!] rule {idx}: unknown key '{k}' (use layers= and tensors=)")
    if not pats:
        sys.exit(f"[!] rule {idx}: no tensors given")
    return (f"rule {idx}", list(dict.fromkeys(pats)), layers)


def build_rules(args):
    legacy = (any(getattr(args, f"swap_{n}") is not None for n, *_ in SWAP_FLAGS)
              or any(getattr(args, f"swap_{g}") is not None for g in GROUPS)
              or args.extra or args.layers)
    if args.rule:
        if legacy:
            sys.exit("[!] --rule cannot be combined with --swap-*, --extra or --layers; put everything in rules")
        return [parse_rule(s, i + 1) for i, s in enumerate(args.rule)]
    pats = resolve_patterns(args)
    if not pats:
        sys.exit("[!] nothing selected (all --swap-* flags are false and no --extra/--rule given)")
    return [("flags", pats, parse_layers(args.layers) if args.layers else None)]


def diagnose_missing(label, pat, lyr, base):
    """Explain WHY a pattern matched nothing and suggest tensor kinds that do exist."""
    names = [t.name for _, r in base for t in r.tensors]
    hit = [n for n in names if fnmatch.fnmatchcase(n, pat)]
    if hit and lyr is not None:
        have = sorted({int(LAYER_RE.match(n).group(1)) for n in hit if LAYER_RE.match(n)})
        print(f"[warn] {label}: '{pat}' exists in layers {have} but none of them is in this rule's layer list")
        return
    print(f"[warn] {label}: '{pat}' matched no tensor in the shard(s) you passed "
          f"(different name, or it lives in a shard you did not pass)")
    kinds = sorted({LAYER_RE.sub("blk.*.", n) for n in names if LAYER_RE.match(n)})
    stem = re.sub(r"^blk\.\*\.|\.weight$", "", pat)
    cand = [k for k in kinds if stem in k] or [k for k in kinds if stem.split("_")[0] in k]
    if cand:
        print("       similar tensor kinds in these shards: " + ", ".join(cand[:14]))
    print("       run `udplus_swapper.py inspect <shards> --tensors` to see every tensor kind and its layers")


def parse_args(argv=None):
    top = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = top.add_subparsers(dest="cmd")

    ap = sub.add_parser("swap", help="rewrite base shards with donor tensors")
    ap.add_argument("--base", nargs="+", required=True, help="shard(s) of the model to upgrade")
    ap.add_argument("--donor", nargs="+", required=True, help="shard(s) of the donor model")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shard-dir", nargs="*", default=[],
                    help="extra folder(s) to look for base shards you did not pass in --base")
    ap.add_argument("--no-link-siblings", action="store_true",
                    help="do not link/copy unpassed base shards into --out-dir")
    for name, _, default, _g in SWAP_FLAGS:
        ap.add_argument(f"--swap-{name.replace('_', '-')}", f"--swap_{name}", dest=f"swap_{name}",
                        nargs="?", const=True, default=None, type=bool_arg, metavar="BOOL",
                        help=f"(default: {str(default).lower()})")
    for g in GROUPS:
        ap.add_argument(f"--swap-{g}", f"--swap_{g}", dest=f"swap_{g}", nargs="?", const=True,
                        default=None, type=bool_arg, metavar="BOOL",
                        help=f"shortcut for all {g} flags (individual flags override)")
    ap.add_argument("--extra", nargs="*", default=[], help="additional tensor-name globs to swap")
    ap.add_argument("--layers", default=None,
                    help='restrict blk.N.* swaps, e.g. "4-36:4" (=4,8,..,36) or "0-19,30"')
    ap.add_argument("--rule", action="append", default=[], metavar="SPEC",
                    help='repeatable: "layers=0,1,38,39 tensors=attn_qkv_gate,shexp,exps" '
                         '(layers optional; replaces --swap-*/--extra/--layers)')
    ap.add_argument("--preload-gb", type=float, default=4.0,
                    help="max GiB of donor tensors to keep in RAM; the rest is read on the fly (default 4)")
    ap.add_argument("--dry-run", action="store_true", help="show the plan, write nothing")
    ap.add_argument("--list", action="store_true", help="print every tensor that will be swapped")

    ip = sub.add_parser("inspect", help="tensor census of GGUF shard(s): kinds, types, bytes")
    ip.add_argument("files", nargs="+", help="GGUF shard(s) to inspect")
    ip.add_argument("--tensors", action="store_true", help="list every tensor, not just the summary")
    ip.add_argument("--layers", default=None, help='restrict blk.N.* rows, e.g. "4-36:4"')
    ip.add_argument("--json", action="store_true", help="machine-readable output")

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("swap", "inspect", "-h", "--help"):
        argv = ["swap"] + argv            # upstream-compatible: bare flags mean `swap`
    return top.parse_args(argv)


def resolve_patterns(args):
    pats = []
    for name, p, default, group in SWAP_FLAGS:
        v = getattr(args, f"swap_{name}")
        if v is None and group:
            v = getattr(args, f"swap_{group}")
        if v is None:
            v = default
        if v:
            pats += p
    pats += args.extra
    return list(dict.fromkeys(pats))


# --------------------------------------------------------------------------- io helpers
def read_tensor(fh, t):
    """One big sequential read of a tensor's raw bytes (much faster than memmap page-faults)."""
    fh.seek(t.data_offset)
    arr = np.fromfile(fh, dtype=t.data.dtype, count=t.data.size)
    if arr.size != t.data.size:
        raise IOError(f"short read for {t.name}")
    return arr.reshape(t.data.shape)


def fast_read_ok(reader, path):
    """Self-test: direct read of the smallest tensor must equal the memmap view."""
    if not reader.tensors:
        return False
    t = min(reader.tensors, key=lambda x: x.n_bytes)
    try:
        with open(path, "rb") as fh:
            a = np.ascontiguousarray(read_tensor(fh, t)).reshape(-1).view(np.uint8)
            b = np.ascontiguousarray(t.data).reshape(-1).view(np.uint8)
            return bool(np.array_equal(a, b))   # compare BYTES (float NaNs would break a value compare)
    except Exception:
        return False


def norm(p):
    return os.path.normcase(os.path.realpath(p))


def same_file(a, b):
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def link_or_copy(src, dst):
    if same_file(src, dst):      # same path, or already a hard link to it: nothing to do
        return
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
        print(f"[link]    {os.path.basename(dst)} (unchanged, from {src})")
    except OSError:
        shutil.copy2(src, dst)
        print(f"[copy]    {os.path.basename(dst)} (unchanged, from {src})")


def shard_identity(path, reader):
    """-> (prefix, split_no, split_count, out_name). prefix/no/count are None for non-split files."""
    base = os.path.basename(path)
    f_no, f_cnt = reader.fields.get("split.no"), reader.fields.get("split.count")
    if f_no is None or f_cnt is None or int(f_cnt.contents()) <= 1:
        return None, None, None, base
    no, cnt = int(f_no.contents()), int(f_cnt.contents())
    m = SHARD_RE.match(base)
    if m:
        prefix = m.group("prefix")
    else:
        prefix = base[:-5] if base.lower().endswith(".gguf") else base
    out_name = f"{prefix}-{no + 1:05d}-of-{cnt:05d}.gguf"
    if out_name != base:
        print(f"[name]    {base} is shard {no + 1}/{cnt} -> output will be named {out_name}")
    return prefix, no, cnt, out_name


# --------------------------------------------------------------------------- writer
def rewrite_shard(reader, path, fast, out_path, swap, donor_data, donor_src, arch, prov):
    writer = GGUFWriter(out_path, arch, endianess=reader.endianess)

    align = reader.fields.get(Keys.General.ALIGNMENT)
    if align is not None:
        writer.data_alignment = align.contents()

    # copy all KV (incl. split.no / split.count / split.tensors.count)
    for field in reader.fields.values():
        if field.name == Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)

    # provenance stamp: every rewritten shard records exactly what produced it
    for k, v in prov.items():
        writer.add_key_value(k, v, GGUFValueType.STRING)

    plan, total = [], 0
    for t in reader.tensors:
        src = swap.get(t.name, t)  # donor tensor info if swapped, else original
        plan.append((t.name, src))
        total += src.n_bytes
        writer.add_tensor_info(t.name, src.data.shape, src.data.dtype,
                               src.data.nbytes, src.tensor_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    t0 = time.time()
    bar = tqdm(total=total, unit="B", unit_scale=True, unit_divisor=1024,
               desc=os.path.basename(out_path))
    fh = open(path, "rb") if fast else None
    try:
        for name, src in plan:
            if name in swap:
                if name in donor_data:
                    data = donor_data.pop(name)            # preloaded; free RAM as we go
                else:                                      # beyond the preload budget: read now
                    dp, dfast = donor_src[name]
                    if dfast:
                        with open(dp, "rb") as dfh:
                            data = read_tensor(dfh, src)
                    else:
                        data = src.data
            elif fast:
                data = read_tensor(fh, src)
            else:
                data = src.data
            writer.write_tensor_data(data)
            bar.update(src.n_bytes)
    finally:
        if fh:
            fh.close()
        bar.close()
    writer.close()
    dt = max(time.time() - t0, 1e-6)
    print(f"          {total / 2**20:.0f} MiB in {dt:.1f}s = {total / 2**20 / dt:.0f} MiB/s")


# --------------------------------------------------------------------------- inspect
def inspect_file(path, layers=None):
    """One shard's tensor census: {file, arch, block_count, kinds, tensors}."""
    r = GGUFReader(path, "r")
    arch_f = r.fields.get(Keys.General.ARCHITECTURE)
    arch = arch_f.contents() if arch_f is not None else None
    bc_f = r.fields.get(f"{arch}.block_count") if arch else None
    prov = {f.name[len(PROV_PREFIX) + 1:]: f.contents()
            for f in r.fields.values() if f.name.startswith(PROV_PREFIX + ".")}
    kinds, tensors = {}, []
    for t in r.tensors:
        m = LAYER_RE.match(t.name)
        if layers is not None and m and int(m.group(1)) not in layers:
            continue
        kind = LAYER_RE.sub("blk.*.", t.name) if m else t.name
        k = kinds.setdefault(kind, {"count": 0, "types": {}, "bytes": 0})
        k["count"] += 1
        k["types"][t.tensor_type.name] = k["types"].get(t.tensor_type.name, 0) + 1
        k["bytes"] += int(t.n_bytes)
        tensors.append({"name": t.name, "type": t.tensor_type.name,
                        "shape": [int(x) for x in t.shape], "bytes": int(t.n_bytes)})
    return {"file": path, "arch": arch,
            "block_count": int(bc_f.contents()) if bc_f is not None else None,
            "provenance": prov, "kinds": kinds, "tensors": tensors}


def inspect_shards(args):
    layers = parse_layers(args.layers) if args.layers else None
    reports = [inspect_file(p, layers) for p in args.files]
    if args.json:
        print(json.dumps(reports, indent=2))
        return 0
    for rep in reports:
        print(f"{rep['file']}: arch={rep['arch']} blocks={rep['block_count']} "
              f"tensors={len(rep['tensors'])}")
        for k, v in rep["provenance"].items():
            print(f"  prov {PROV_PREFIX}.{k} = {v}")
        width = max((len(k) for k in rep["kinds"]), default=0)
        for kind in sorted(rep["kinds"]):
            k = rep["kinds"][kind]
            types = "/".join(f"{n}x{c}" for n, c in sorted(k["types"].items()))
            print(f"  {kind:<{width}} x{k['count']:<4} {types:<24} {k['bytes'] / 2**20:9.2f} MiB")
        if args.tensors:
            for t in rep["tensors"]:
                print(f"    {t['name']:<48} {t['type']:>8} {t['bytes'] / 2**20:9.2f} MiB")
    return 0


# --------------------------------------------------------------------------- main
def swap_main(args):
    rules = build_rules(args)
    for label, pats, lyr in rules:
        print(f"[{label}] tensors: {', '.join(pats)}")
        print(f"         layers: {sorted(lyr) if lyr is not None else 'all'}")

    out_dir = os.path.abspath(args.out_dir)
    for p in args.base:
        if norm(os.path.dirname(os.path.abspath(p))) == norm(out_dir):
            sys.exit("[!] --out-dir must be different from the base shard directory")

    base = [(p, GGUFReader(p, "r")) for p in args.base]
    donor = [(p, GGUFReader(p, "r")) for p in args.donor]
    fast = {p: fast_read_ok(r, p) for p, r in base + donor}
    for p, ok in fast.items():
        if not ok:
            print(f"[warn] fast read self-test failed for {os.path.basename(p)}; using memmap there")

    donor_by_name = {t.name: (p, t) for p, r in donor for t in r.tensors}
    ident = {p: shard_identity(p, r) for p, r in base}
    search_dirs = list(dict.fromkeys(
        [os.path.dirname(os.path.abspath(p)) for p in args.base] +
        [os.path.abspath(d) for d in args.shard_dir]))

    # architecture string (only the first shard normally has it)
    arch = None
    for _, r in base:
        f = r.fields.get(Keys.General.ARCHITECTURE)
        if f is not None:
            arch = f.contents()
            break
    if arch is None:  # e.g. only a later shard was passed: look at shard 1 next to it
        for p in args.base:
            prefix, _, cnt, _ = ident[p]
            if prefix is None:
                continue
            for d in search_dirs:
                c = os.path.join(d, f"{prefix}-00001-of-{cnt:05d}.gguf")
                if os.path.isfile(c):
                    f = GGUFReader(c, "r").fields.get(Keys.General.ARCHITECTURE)
                    if f is not None:
                        arch = f.contents()
                        break
            if arch:
                break
    if arch is None:
        sys.exit("[!] could not find general.architecture (pass shard 1, or use --shard-dir)")

    block_count = None
    for _, r in base:
        f = r.fields.get(f"{arch}.block_count")
        if f is not None:
            block_count = int(f.contents())
            break

    # ---- select tensors ------------------------------------------------
    if block_count:
        print(f"[info] model has {block_count} blocks (blk.0 .. blk.{block_count - 1})")
        for label, _p, lyr in rules:
            bad = sorted(x for x in (lyr or []) if x >= block_count)
            if bad:
                print(f"[warn] {label}: layers {bad} do not exist (model has {block_count} blocks)")

    by_key = {}
    for _, r in base:
        for t in r.tensors:
            m = LAYER_RE.match(t.name)
            done = False
            for ri, (_label, pats, lyr) in enumerate(rules):
                for pat in pats:
                    if fnmatch.fnmatchcase(t.name, pat):
                        if lyr is not None and m and int(m.group(1)) not in lyr:
                            continue
                        by_key.setdefault((ri, pat), []).append(t)
                        done = True
                        break
                if done:
                    break

    swap = {}
    for ri, pat in [(i, p) for i, (_l, ps, _y) in enumerate(rules) for p in ps]:
        label, _ps, layers = rules[ri]
        ts = by_key.get((ri, pat), [])
        if not ts:
            diagnose_missing(label, pat, layers, base)
            continue
        b_types, d_types, b_sz, d_sz = set(), set(), 0, 0
        for b in ts:
            if b.name not in donor_by_name:
                sys.exit(f"[!] '{b.name}' not found in the donor shard(s) you passed (pass all donor shards)")
            _, d = donor_by_name[b.name]
            if list(b.shape) != list(d.shape):
                sys.exit(f"[!] shape mismatch for {b.name}: {list(b.shape)} vs {list(d.shape)}")
            swap[b.name] = d
            b_types.add(b.tensor_type.name)
            d_types.add(d.tensor_type.name)
            b_sz += b.n_bytes
            d_sz += d.n_bytes
            if args.list:
                print(f"  {b.name:<40} {b.tensor_type.name:>6} -> {d.tensor_type.name:<6} "
                      f"{b.n_bytes / 2**20:8.2f} -> {d.n_bytes / 2**20:8.2f} MiB")
        print(f"[swap] {label:<7} {pat:<34} x{len(ts):<3} {'/'.join(sorted(b_types))} -> {'/'.join(sorted(d_types))}  "
              f"{b_sz / 2**20:.0f} -> {d_sz / 2**20:.0f} MiB")
        if block_count and layers is None and pat.startswith("blk.") and len(ts) < block_count:
            print(f"       note: only {len(ts)} of {block_count} layers are in the shard(s) you passed; "
                  f"the rest stay as they are")
    if not swap:
        sys.exit("[!] nothing to swap")

    prov = {
        f"{PROV_PREFIX}.tool": f"udplus_swapper.py (port of {SOURCE_REPO}, Apache-2.0)",
        f"{PROV_PREFIX}.utc": datetime.datetime.now(datetime.timezone.utc)
                              .isoformat(timespec="seconds"),
        f"{PROV_PREFIX}.base": ",".join(os.path.basename(p) for p in args.base),
        f"{PROV_PREFIX}.donor": ",".join(os.path.basename(p) for p in args.donor),
        f"{PROV_PREFIX}.tensors": str(len(swap)),
        f"{PROV_PREFIX}.rules": json.dumps(
            [{"label": lbl, "patterns": ps, "layers": sorted(y) if y else None}
             for lbl, ps, y in rules]),
    }

    touched = [p for p, r in base if any(t.name in swap for t in r.tensors)]
    old_total = sum(t.n_bytes for _, r in base for t in r.tensors if t.name in swap)
    new_total = sum(d.n_bytes for d in swap.values())
    need = sum(os.path.getsize(p) for p in touched) + max(new_total - old_total, 0)
    print(f"[info] {len(swap)} tensors to swap ({old_total / 2**30:.2f} -> {new_total / 2**30:.2f} GiB); "
          f"rewriting {len(touched)} shard(s), need ~{need / 2**30:.1f} GiB")

    if args.dry_run:
        print("[dry-run] nothing written")
        return

    os.makedirs(out_dir, exist_ok=True)
    free = shutil.disk_usage(out_dir).free
    print(f"[info] free space in --out-dir: {free / 2**30:.1f} GiB")
    if free < need * 1.02:
        sys.exit("[!] not enough free space in --out-dir")

    # ---- preload donor tensors (file order, up to a RAM budget); the rest is read on the fly --
    donor_src = {name: (donor_by_name[name][0], fast[donor_by_name[name][0]]) for name in swap}
    budget = int(args.preload_gb * 2**30)
    donor_data, per_file, used, lazy = {}, {}, 0, 0
    for name, d in swap.items():
        p, _ = donor_by_name[name]
        per_file.setdefault(p, []).append(d)
    for p, ts in per_file.items():
        ts.sort(key=lambda t: t.data_offset)
        pick = []
        for t in ts:
            if used + t.n_bytes <= budget:
                pick.append(t)
                used += t.n_bytes
            else:
                lazy += 1
        if not pick:
            continue
        fh = open(p, "rb") if fast[p] else None
        try:
            for t in tqdm(pick, desc=f"reading donor {os.path.basename(p)}", unit="tensor"):
                donor_data[t.name] = read_tensor(fh, t) if fh else np.array(t.data)
        finally:
            if fh:
                fh.close()
    if lazy:
        print(f"[info] {used / 2**30:.2f} GiB preloaded; {lazy} larger tensor(s) will be read on the fly")

    # ---- process shard by shard ----------------------------------------
    for path, reader in base:
        out_path = os.path.join(out_dir, ident[path][3])
        mine = {t.name: swap[t.name] for t in reader.tensors if t.name in swap}
        if not mine:
            link_or_copy(path, out_path)
        else:
            print(f"[rewrite] {os.path.basename(path)}: {len(mine)} tensor(s) replaced")
            if os.path.lexists(out_path):
                if norm(out_path) == norm(path):
                    sys.exit("[!] output path is the input file itself; refusing to overwrite")
                # may be a hard link to an original left by an earlier run: remove the NAME only,
                # so the write below creates a brand-new file and can never alter the original
                os.remove(out_path)
            rewrite_shard(reader, path, fast[path], out_path, mine, donor_data, donor_src, arch, prov)

    # ---- bring along the shards that were not passed -------------------
    groups = {}
    for path in args.base:
        prefix, no, cnt, _ = ident[path]
        if cnt:
            groups.setdefault((prefix, cnt), set()).add(no)
    for (prefix, cnt), have in groups.items():
        for k in range(cnt):
            if k in have:
                continue
            name = f"{prefix}-{k + 1:05d}-of-{cnt:05d}.gguf"
            src = next((os.path.join(d, name) for d in search_dirs
                        if os.path.isfile(os.path.join(d, name))), None)
            if src is None:
                print(f"[warn] shard {name} not found; put the original next to the output "
                      f"(or use --shard-dir) or llama.cpp will not load the model")
            elif args.no_link_siblings:
                print(f"[skip] {name} found at {src} but --no-link-siblings is set")
            else:
                link_or_copy(src, os.path.join(out_dir, name))

    first = sorted(set(v[3] for v in ident.values()))[0]
    print(f"[done] output in {out_dir}  (load: {first if '00001-of' in first else '<the -00001-of-N file>'})")
    return 0


def main(argv=None):
    args = parse_args(argv)
    if args.cmd == "inspect":
        return inspect_shards(args)
    return swap_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
