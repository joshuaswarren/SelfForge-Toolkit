#!/usr/bin/env python3
"""GSQ-RCO non-uniform GGUF packs for a SelfForge-35B fine-tune.

GSQ (Gumbel-Softmax scalar quantization, arXiv:2604.18556) learns each
tensor's grid; RCO (Riemannian constrained optimization,
arXiv:2605.00649) picks one GGUF type per tensor under an exact size
budget. ISTA-DASLab ran both on Qwen4-35B-A3B and published the result
as GGUF builds (Q3_K 3.50 bpw, IQ2_S 2.75 bpw, ...). UkisAI rebuilt them
for Swift-Qwen4-35B-A3B by keeping the per-tensor allocation and every
tensor its fine-tune left unchanged.

SelfForge-35B is a LoRA on Swift-Qwen4-35B-A3B, so this script does the
same transplant against the Swift GSQ-RCO "donor" build:

  * tensors the fine-tune did not change keep the donor's GSQ bytes,
    byte for byte (the routed experts, ~93% of the weights);
  * tensors the fine-tune changed are requantized from our merged BF16
    GGUF with llama-quantize, at exactly the donor's type for that
    tensor (imatrix when the type needs one);
  * the output carries the donor's allocation, size and split layout,
    so the donor's n-gram table (file 2 of 2) serves it unchanged.

    quantize_gsq_rco.py plan  --donor D.gguf --merged M.gguf --base B.gguf
    quantize_gsq_rco.py build --donor D.gguf --merged M.gguf --base B.gguf \\
        --llama-quantize /path/llama-quantize --imatrix sf.imatrix \\
        --out SelfForge-35B-GSQ-RCO-Q3_K-00001-of-00002.gguf

"Changed" is decided per tensor: with --base (the un-tuned Swift BF16
GGUF) a tensor is changed when its bytes differ from the base; with
--touched REGEX (repeatable) the regexes name the changed tensors. One
of the two is required. A changed tensor that the donor's main file
does not carry is a hard error: the pack could not ship it.

The build ends in a mandatory gate: allocation equal to the donor,
untouched tensors bit-identical to the donor, requantized tensors
bit-identical to llama-quantize's output, and the base-less integer
audit from verify_export.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

GSQ_RCO_KEY = "selfforge.gsq_rco"
# llama.cpp refuses these destination types without an imatrix
# (tensor_requires_imatrix in src/llama-quant.cpp).
IMATRIX_TYPES = {"IQ3_XXS", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ1_M", "IQ1_S"}
IMATRIX_EXEMPT_NAMES = {"token_embd.weight", "per_layer_token_embd.weight",
                        "output.weight"}
EMBEDDING_NAMES = {"token_embd.weight"}


def import_gguf(gguf_py: str | None):
    """gguf-py must know every type the donor uses (Q2_0 is recent):
    point --gguf-py at the llama.cpp checkout's gguf-py when PyPI lags."""
    if gguf_py:
        sys.path.insert(0, gguf_py)
    import gguf
    return gguf


@dataclass
class TensorInfo:
    name: str
    type_name: str
    shape: tuple
    n_elements: int
    n_bytes: int


@dataclass
class Plan:
    donor: str
    merged: str
    tensors: list = field(default_factory=list)   # dicts, donor order
    touched: list = field(default_factory=list)
    extras: list = field(default_factory=list)     # merged-only tensors
    split_count: int = 1

    def summary(self) -> dict:
        by_type: dict[str, int] = {}
        q_bits = q_elems = total = touched_bytes = 0
        for t in self.tensors:
            by_type[t["type"]] = by_type.get(t["type"], 0) + 1
            total += t["n_bytes"]
            if t["touched"]:
                touched_bytes += t["n_bytes"]
            if t["name"] not in EMBEDDING_NAMES and len(t["shape"]) > 1:
                q_bits += 8 * t["n_bytes"]
                q_elems += t["n_elements"]
        return {
            "tensors": len(self.tensors),
            "touched": len(self.touched),
            "touched_bytes": touched_bytes,
            "donor_bytes_kept": total - touched_bytes,
            "tensor_bytes": total,
            # bpw over the matrix weights, token embedding excluded —
            # the convention of the ISTA-DASLab model card
            "bpw": round(q_bits / q_elems, 4) if q_elems else None,
            "split_count": self.split_count,
            "types": dict(sorted(by_type.items())),
            "imatrix_required": sorted({t["type"] for t in self.tensors
                                        if t["touched"]
                                        and t["type"] in IMATRIX_TYPES
                                        and t["name"] not in IMATRIX_EXEMPT_NAMES}),
            "extras_left_to_companion_files": self.extras,
        }


def split_paths(gguf, path: Path) -> list[Path]:
    """All shard paths of a (possibly split) GGUF, given any shard."""
    r = gguf.GGUFReader(path, "r")
    f = r.fields.get("split.count")
    if f is None:
        return [path]
    count = int(f.contents())
    m = re.match(r"(.*)-\d{5}-of-\d{5}\.gguf$", path.name)
    if not m:
        return [path]
    return [path.with_name(f"{m.group(1)}-{i:05d}-of-{count:05d}.gguf")
            for i in range(1, count + 1)]


def read_tensors(gguf, path: Path, all_splits: bool = True) -> dict:
    """name -> (TensorInfo, ReaderTensor) for one file or a split set."""
    out = {}
    paths = split_paths(gguf, path) if all_splits else [path]
    for p in paths:
        if not p.exists():
            raise SystemExit(f"missing shard {p}")
        r = gguf.GGUFReader(p, "r")
        for t in r.tensors:
            out[t.name] = (TensorInfo(t.name, t.tensor_type.name,
                                      tuple(int(x) for x in t.shape),
                                      int(t.n_elements), int(t.n_bytes)), t)
    return out


def tensor_sha(t) -> str:
    return hashlib.sha256(memoryview(t.data).cast("B")).hexdigest()


def changed_tensors(gguf, merged: dict, base: Path | None,
                    patterns: list[str]) -> set[str]:
    """Names whose weights the fine-tune changed."""
    if base is None and not patterns:
        raise SystemExit("need --base (byte diff) or --touched REGEX")
    touched = set()
    regs = [re.compile(p) for p in patterns]
    for name in merged:
        if any(r.search(name) for r in regs):
            touched.add(name)
    if base is not None:
        base_t = read_tensors(gguf, base)
        for name, (info, t) in merged.items():
            b = base_t.get(name)
            if b is None or b[0].type_name != info.type_name \
                    or b[0].shape != info.shape \
                    or tensor_sha(b[1]) != tensor_sha(t):
                touched.add(name)
    return touched


def make_plan(gguf, donor: Path, merged: Path, base: Path | None,
              patterns: list[str]) -> Plan:
    donor_t = read_tensors(gguf, donor, all_splits=False)
    merged_t = read_tensors(gguf, merged)
    missing = [n for n in donor_t if n not in merged_t]
    if missing:
        raise SystemExit(f"merged model lacks donor tensors: {missing[:8]}")
    bad = [n for n, (d, _) in donor_t.items()
           if merged_t[n][0].shape != d.shape]
    if bad:
        raise SystemExit(f"shape mismatch vs donor: {bad[:8]} — the donor "
                         "must be a build of the fine-tune's base model")
    touched = changed_tensors(gguf, merged_t, base, patterns)
    extras = sorted(n for n in merged_t if n not in donor_t)
    lost = sorted(set(extras) & touched)
    if lost:
        raise SystemExit(f"changed tensors outside the donor main file: "
                         f"{lost[:8]} — the pack cannot ship them")
    donor_r = gguf.GGUFReader(donor, "r")
    split_f = donor_r.fields.get("split.count")
    split_count = int(split_f.contents()) if split_f is not None else 1
    plan = Plan(str(donor), str(merged), extras=extras, split_count=split_count)
    for name, (d, _) in donor_t.items():
        plan.tensors.append({"name": name, "type": d.type_name,
                             "shape": list(d.shape),
                             "n_elements": d.n_elements,
                             "n_bytes": d.n_bytes,
                             "touched": name in touched})
        if name in touched:
            plan.touched.append(name)
    return plan


def tensor_type_lines(plan: Plan, merged_types: dict[str, str]) -> list[str]:
    """llama-quantize --tensor-type-file lines. Changed tensors get the
    donor's type; every other tensor is pinned to its own current type,
    so llama-quantize only copies it — quantizing the untouched experts
    would cost an hour and the bytes are discarded anyway."""
    want = {t["name"]: t["type"] for t in plan.tensors if t["touched"]}
    lines = []
    for name, cur in merged_types.items():
        typ = want.get(name, cur)
        lines.append(f"^{re.escape(name)}$={typ.lower()}")
    return lines


def requantize(plan: Plan, merged: Path, merged_types: dict[str, str],
               llama_quantize: str, imatrix: str | None, workdir: Path,
               threads: int) -> Path:
    need = plan.summary()["imatrix_required"]
    if need and not imatrix:
        raise SystemExit(f"changed tensors land on {need}, which llama.cpp "
                         "will not quantize without --imatrix")
    types_file = workdir / "tensor-types.txt"
    types_file.write_text("\n".join(tensor_type_lines(plan, merged_types))
                          + "\n")
    out = workdir / "requant.gguf"
    cmd = [llama_quantize, "--keep-split", "--tensor-type-file",
           str(types_file)]
    if imatrix:
        cmd += ["--imatrix", imatrix]
    # Q8_0 is only the nominal file type; every tensor is overridden.
    cmd += [str(merged), str(out), "Q8_0", str(threads)]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    if out.exists():
        return out
    shards = sorted(workdir.glob("requant-00001-of-*.gguf"))
    if not shards:
        raise SystemExit("llama-quantize wrote no output")
    return shards[0]


def copy_metadata(gguf, src, writer, donor_reader, extra: dict,
                  override_name: str | None = None):
    """Our merged model's metadata (tokenizer, chat template, hparams),
    with the donor's file type and split layout."""
    from_donor = {"general.file_type"} | {
        f for f in donor_reader.fields if f.startswith("split.")}
    for f in src.fields.values():
        name = f.name
        if name == "general.architecture" or name in from_donor \
                or name.startswith(("GGUF.", "split.", GSQ_RCO_KEY)):
            continue
        if override_name and name == "general.name":
            continue
        _add_field(gguf, writer, f)
    for name in sorted(from_donor):
        f = donor_reader.fields.get(name)
        if f is not None:
            _add_field(gguf, writer, f)
    if override_name:
        writer.add_key_value("general.name", override_name,
                             gguf.GGUFValueType.STRING)
    for k, v in extra.items():
        writer.add_key_value(k, v, gguf.GGUFValueType.STRING)


def _add_field(gguf, writer, f):
    vtype = f.types[0]
    sub = f.types[-1] if vtype == gguf.GGUFValueType.ARRAY else None
    writer.add_key_value(f.name, f.contents(), vtype, sub_type=sub)


def assemble(gguf, plan: Plan, donor: Path, requant: Path | None,
             meta_src: Path, out: Path, name: str | None) -> None:
    donor_r = gguf.GGUFReader(donor, "r")
    meta_r = gguf.GGUFReader(meta_src, "r")
    req_t = ({n: t for n, (_, t) in read_tensors(gguf, requant).items()}
             if requant is not None else {})
    donor_t = {t.name: t for t in donor_r.tensors}
    arch = donor_r.fields["general.architecture"].contents()
    w = gguf.GGUFWriter(out, arch=arch, endianess=donor_r.endianess)
    extra = {f"{GSQ_RCO_KEY}.donor": Path(donor).name,
             f"{GSQ_RCO_KEY}.requantized": ",".join(plan.touched)}
    copy_metadata(gguf, meta_r, w, donor_r, extra, override_name=name)
    sources = []
    for t in plan.tensors:
        src = req_t[t["name"]] if t["touched"] else donor_t[t["name"]]
        if src.tensor_type.name != t["type"] or int(src.n_bytes) != t["n_bytes"]:
            raise SystemExit(
                f"{t['name']}: llama-quantize gave {src.tensor_type.name} "
                f"({src.n_bytes} B), donor has {t['type']} ({t['n_bytes']} B)")
        if tuple(int(x) for x in src.shape) != tuple(t["shape"]):
            raise SystemExit(
                f"{t['name']}: shape {tuple(int(x) for x in src.shape)} != "
                f"donor {tuple(t['shape'])}")
        sources.append(src)
        w.add_tensor_info(src.name, src.data.shape, src.data.dtype,
                          src.data.nbytes, src.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for src in sources:
        w.write_tensor_data(src.data, tensor_endianess=donor_r.endianess)
    w.close()


def gate(gguf, plan: Plan, donor: Path, requant: Path | None,
         out: Path) -> list:
    """Every check must hold; returns the failures."""
    errs = []
    out_t = {t.name: t for t in gguf.GGUFReader(out, "r").tensors}
    donor_t = {t.name: t for t in gguf.GGUFReader(donor, "r").tensors}
    req_t = ({n: t for n, (_, t) in read_tensors(gguf, requant).items()}
             if requant is not None else {})
    if list(out_t) != [t["name"] for t in plan.tensors]:
        errs.append("tensor set/order differs from the donor")
    for t in plan.tensors:
        o = out_t.get(t["name"])
        if o is None:
            continue
        if o.tensor_type.name != t["type"]:
            errs.append(f"{t['name']}: type {o.tensor_type.name} != donor "
                        f"{t['type']}")
            continue
        if tuple(int(x) for x in o.shape) != tuple(t["shape"]):
            errs.append(f"{t['name']}: shape {tuple(int(x) for x in o.shape)} "
                        f"!= donor {tuple(t['shape'])}")
            continue
        if int(o.n_bytes) != t["n_bytes"]:
            errs.append(f"{t['name']}: n_bytes {o.n_bytes} != donor "
                        f"{t['n_bytes']}")
            continue
        ref = req_t[t["name"]] if t["touched"] else donor_t[t["name"]]
        if tensor_sha(o) != tensor_sha(ref):
            src = "llama-quantize" if t["touched"] else "donor"
            errs.append(f"{t['name']}: bytes differ from {src}")
    return errs


def verify_pack(gguf, donor: Path, pack: Path,
                gguf_py: str | None = None,
                base_safetensors: Path | None = None) -> list:
    """Standalone post-build verification of a GSQ-RCO pack against its donor."""
    errs = []
    donor_r = gguf.GGUFReader(donor, "r")
    pack_r = gguf.GGUFReader(pack, "r")
    donor_t = {t.name: t for t in donor_r.tensors}
    pack_t = {t.name: t for t in pack_r.tensors}
    if list(pack_t) != list(donor_t):
        errs.append("tensor set/order differs from the donor")
    req_field = pack_r.fields.get(f"{GSQ_RCO_KEY}.requantized")
    touched = ({x for x in req_field.contents().split(",") if x}
               if req_field is not None else set())
    for name, d in donor_t.items():
        p = pack_t.get(name)
        if p is None:
            continue
        if p.tensor_type != d.tensor_type:
            errs.append(f"{name}: type {p.tensor_type.name} != donor "
                        f"{d.tensor_type.name}")
            continue
        if tuple(int(x) for x in p.shape) != tuple(int(x) for x in d.shape):
            errs.append(f"{name}: shape {tuple(int(x) for x in p.shape)} != "
                        f"donor {tuple(int(x) for x in d.shape)}")
            continue
        if int(p.n_bytes) != int(d.n_bytes):
            errs.append(f"{name}: n_bytes {p.n_bytes} != donor {d.n_bytes}")
            continue
        if name not in touched and tensor_sha(p) != tensor_sha(d):
            errs.append(f"{name}: untouched tensor bytes differ from donor")
    errs += integer_audit(pack, gguf_py, base_safetensors=base_safetensors)
    return errs


def integer_audit(out: Path, gguf_py: str | None,
                  base_safetensors: Path | None = None) -> list:
    """verify_export.py PLE integer-integrity audit (COS-878 signature)."""
    import os
    script = Path(__file__).with_name("verify_export.py")
    env = dict(os.environ)
    if gguf_py:
        env["PYTHONPATH"] = os.pathsep.join(
            p for p in (gguf_py, env.get("PYTHONPATH")) if p)
    cmd = [sys.executable, str(script), "--export", str(out)]
    if base_safetensors is not None:
        cmd += ["--base", str(base_safetensors)]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env,
                       check=False)
    return [] if r.returncode == 0 else [f"verify_export: {r.stdout}{r.stderr}"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="GSQ-RCO non-uniform GGUF pack for a SelfForge fine-tune")
    ap.add_argument("cmd", choices=["plan", "build", "verify"])
    ap.add_argument("--donor", type=Path, required=True,
                    help="GSQ-RCO build of the base, file 1 of its split")
    ap.add_argument("--merged", type=Path,
                    help="our merged fine-tune as BF16 GGUF (any shard)")
    ap.add_argument("--base", type=Path,
                    help="the un-tuned base as BF16 GGUF; changed = bytes differ")
    ap.add_argument("--base-safetensors", type=Path,
                    help="optional base safetensors dir for full verify_export")
    ap.add_argument("--touched", action="append", default=[],
                    help="regex naming changed tensors (repeatable)")
    ap.add_argument("--llama-quantize", default="llama-quantize")
    ap.add_argument("--imatrix")
    ap.add_argument("--out", type=Path,
                    help="output GGUF path (for build) or pack to check (verify)")
    ap.add_argument("--name", help="general.name for the pack")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--workdir", type=Path,
                    help="scratch for the requantized copy (default: tmp)")
    ap.add_argument("--plan-json", type=Path)
    ap.add_argument("--gguf-py", help="llama.cpp gguf-py dir to import")
    a = ap.parse_args(argv)
    gguf = import_gguf(a.gguf_py)

    if a.cmd == "verify":
        if a.out is None:
            ap.error("verify needs --out <pack.gguf>")
        errs = verify_pack(gguf, a.donor, a.out, a.gguf_py, a.base_safetensors)
        if errs:
            print("VERIFY FAIL", *errs, sep="\n  ")
            return 1
        print(f"VERIFY PASS {a.out} ({a.out.stat().st_size} bytes)")
        return 0

    if a.merged is None:
        ap.error(f"{a.cmd} needs --merged")

    plan = make_plan(gguf, a.donor, a.merged, a.base, a.touched)
    summary = plan.summary()
    print(json.dumps(summary, indent=1))
    if a.plan_json:
        a.plan_json.write_text(json.dumps(
            {"summary": summary, "tensors": plan.tensors}, indent=1))
    if a.cmd == "plan":
        return 0
    if a.out is None:
        ap.error("build needs --out")

    if not plan.touched:
        assemble(gguf, plan, a.donor, None, a.merged, a.out, a.name)
        errs = (gate(gguf, plan, a.donor, None, a.out)
                + integer_audit(a.out, a.gguf_py, a.base_safetensors))
    else:
        merged_types = {n: info.type_name
                        for n, (info, _) in read_tensors(gguf, a.merged).items()}
        with tempfile.TemporaryDirectory(dir=a.workdir) as td:
            req = requantize(plan, a.merged, merged_types, a.llama_quantize,
                             a.imatrix, Path(td), a.threads)
            assemble(gguf, plan, a.donor, req, req, a.out, a.name)
            errs = (gate(gguf, plan, a.donor, req, a.out)
                    + integer_audit(a.out, a.gguf_py, a.base_safetensors))
    if errs:
        print("GATE FAIL", *errs, sep="\n  ")
        a.out.unlink(missing_ok=True)
        return 1
    print(f"GATE PASS {a.out} ({a.out.stat().st_size} bytes, "
          f"{summary['touched']} tensors requantized, "
          f"{summary['donor_bytes_kept']} donor bytes kept)")
    if plan.split_count > 1:
        print(f"NOTE: donor has split.count={plan.split_count}; pair "
              f"companion shard(s) (e.g. n-gram/engram 00002-of-"
              f"{plan.split_count:05d}.gguf) alongside {a.out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
