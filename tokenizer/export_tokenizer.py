#!/usr/bin/env python3
"""Export a HuggingFace tokenizer.json to the compact ftok.bin format
consumed by fast_tokenizer.c.

Supported:
  * BPE  - GPT-2 style byte-level (ByteLevel pretokenizer) and plain BPE
           (Llama style: raw UTF-8 symbols, optional byte_fallback).
  * Unigram - SentencePiece style (Precompiled charsmap + WhitespaceSplit +
           Metaspace).

Unsupported models (WordPiece, BertNormalizer, unknown pretokenizers) raise.
"""
import base64
import json
import struct
import sys
import unicodedata

MAGIC = 0x314B5446  # 'FTK1'
VERSION = 1

MODEL_BPE = 0
MODEL_UNIGRAM = 1

FLAG_BYTE_FALLBACK = 1 << 0
FLAG_METASPACE_PREFIX = 1 << 1   # Metaspace add_prefix_space (unigram)
FLAG_BYTE_LEVEL = 1 << 2         # ByteLevel pretokenizer (GPT2/Qwen style)
FLAG_GPT2_PATTERN = 1 << 3       # classic GPT-2 regex instead of Qwen/o200k
FLAG_PLAIN_BPE = 1 << 4          # no pretokenizer: whole text is one pretoken
FLAG_WS_SPLIT = 1 << 5           # unigram: WhitespaceSplit before Metaspace

# ---------------------------------------------------------------------------
# Unicode range tables for \p{L}, \p{M}, \p{N} as understood by the Rust
# `regex` crate (general categories). Generated once at export time.
# ---------------------------------------------------------------------------

def _compress(cps):
    out = []
    s = p = cps[0]
    for c in cps[1:]:
        if c == p + 1:
            p = c
        else:
            out.append((s, p))
            s = p = c
    out.append((s, p))
    return out


def unicode_tables():
    cats = {"L": [], "M": [], "N": []}
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        try:
            cat = unicodedata.category(chr(cp))
        except ValueError:
            continue
        if cat[0] in cats:
            cats[cat[0]].append(cp)
    return {k: _compress(v) for k, v in cats.items()}


# ---------------------------------------------------------------------------
# tokenizer.json inspection
# ---------------------------------------------------------------------------

QWEN_PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
                r"|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+"
                r"|\s+(?!\S)|\s+")
GPT2_PATTERN = (r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+"
                 r"| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+")


def _regex_of(pattern):
    if isinstance(pattern, str):
        return pattern
    if isinstance(pattern, dict):
        return pattern.get("Regex")
    return None


def inspect(tok):
    """Return a spec dict or raise ValueError."""
    model = tok["model"]
    mtype = model["type"]
    spec = {"model_type": MODEL_BPE if mtype == "BPE" else MODEL_UNIGRAM,
            "flags": 0, "unk_id": -1, "charsmap": None,
            "prepend": None, "replaces": [], "byte_fallback": False,
            "ws_split": False}

    if mtype == "BPE":
        spec["vocab"] = model["vocab"]          # dict token->id
        spec["merges"] = model.get("merges") or []
        spec["byte_fallback"] = bool(model.get("byte_fallback"))
        if spec["byte_fallback"]:
            spec["flags"] |= FLAG_BYTE_FALLBACK
    elif mtype == "Unigram":
        spec["vocab"] = model["vocab"]          # list [piece, score]
        spec["unk_id"] = model.get("unk_id", -1)
        spec["byte_fallback"] = bool(model.get("byte_fallback"))
        if spec["byte_fallback"]:
            spec["flags"] |= FLAG_BYTE_FALLBACK
    else:
        raise ValueError(f"unsupported model type {mtype!r}")

    norm = tok.get("normalizer")
    if norm:
        _norm(spec, norm)

    pt = tok.get("pre_tokenizer")
    if mtype == "BPE":
        _bpe_pretok(spec, pt)
    else:
        _uni_pretok(spec, pt)

    spec["added"] = [
        (t["id"], t["content"].encode("utf-8"), bool(t.get("special", False)))
        for t in tok.get("added_tokens", [])
    ]
    return spec


def _norm(spec, norm):
    t = norm.get("type")
    if t == "Sequence":
        for sub in norm.get("normalizers", []):
            _norm(spec, sub)
        return
    if t == "Prepend":
        spec["prepend"] = norm["prepend"].encode("utf-8")
    elif t == "Replace":
        pat = norm.get("pattern")
        s = pat.get("String") if isinstance(pat, dict) else pat
        if s is None:
            raise ValueError("only String Replace patterns supported")
        spec["replaces"].append((s.encode("utf-8"),
                                 norm["content"].encode("utf-8")))
    elif t == "Precompiled":
        spec["charsmap"] = base64.b64decode(norm["precompiled_charsmap"])
    elif t == "NFC":
        pass  # input assumed NFC; identity on NFC text
    elif t in ("Strip", "BertNormalizer"):
        raise ValueError(f"unsupported normalizer {t!r}")
    else:
        raise ValueError(f"unsupported normalizer {t!r}")


def _bpe_pretok(spec, pt):
    """Classify the BPE pretokenizer chain."""
    if pt is None:
        spec["flags"] |= FLAG_PLAIN_BPE
        return
    items = pt.get("pretokenizers", [pt]) if pt.get("type") == "Sequence" else [pt]
    saw_bytelevel = False
    saw_split = False
    for it in items:
        t = it.get("type")
        if t == "ByteLevel":
            saw_bytelevel = True
            spec["flags"] |= FLAG_BYTE_LEVEL
        elif t == "Split":
            pat = _regex_of(it.get("pattern"))
            if pat == GPT2_PATTERN:
                spec["flags"] |= FLAG_GPT2_PATTERN
            elif pat == QWEN_PATTERN:
                pass  # default pattern for byte-level BPE
            else:
                raise ValueError(f"unsupported Split regex: {pat!r}")
            saw_split = True
        else:
            raise ValueError(f"unsupported pretokenizer {t!r}")
    if saw_bytelevel:
        if not saw_split:
            raise ValueError("ByteLevel without Split regex")
    elif saw_split:
        raise ValueError("Split regex without ByteLevel")


def _uni_pretok(spec, pt):
    """Unigram: expect Sequence[WhitespaceSplit, Metaspace] or Metaspace only."""
    if pt is None:
        return
    items = pt.get("pretokenizers", [pt]) if pt.get("type") == "Sequence" else [pt]
    for it in items:
        t = it.get("type")
        if t == "WhitespaceSplit":
            spec["flags"] |= FLAG_WS_SPLIT
            spec["ws_split"] = True
        elif t == "Metaspace":
            if it.get("replacement", "▁") != "▁":
                raise ValueError("Metaspace replacement must be U+2581")
            if it.get("add_prefix_space"):
                spec["flags"] |= FLAG_METASPACE_PREFIX
        else:
            raise ValueError(f"unsupported unigram pretokenizer {t!r}")


# ---------------------------------------------------------------------------
# binary writer
# ---------------------------------------------------------------------------

def write_u32(f, v):
    f.write(struct.pack("<I", v & 0xFFFFFFFF))


def write_bytes(f, b):
    write_u32(f, len(b))
    f.write(b)


def _write_header(f, spec, tabs):
    write_u32(f, MAGIC)
    write_u32(f, VERSION)
    write_u32(f, spec["model_type"])
    write_u32(f, spec["flags"])
    write_u32(f, spec["unk_id"] & 0xFFFFFFFF)
    write_u32(f, 1 if spec.get("ws_split") else 0)
    for k in ("L", "M", "N"):
        rs = tabs[k]
        write_u32(f, len(rs))
        for a, b in rs:
            write_u32(f, a)
            write_u32(f, b)
    cm = spec["charsmap"]
    write_u32(f, len(cm) if cm else 0)
    if cm:
        f.write(cm)
    write_bytes(f, spec["prepend"] or b"")
    write_u32(f, len(spec["replaces"]))
    for pat, content in spec["replaces"]:
        write_bytes(f, pat)
        write_bytes(f, content)
    write_u32(f, len(spec["added"]))
    for tid, content, special in spec["added"]:
        write_u32(f, tid)
        write_bytes(f, content)
        f.write(b"\x01" if special else b"\x00")


def _norm_merges(merges):
    out = []
    for m in merges:
        if isinstance(m, str):
            # legacy "a b" form: split on first space
            a, _, b = m.partition(" ")
            out.append((a, b))
        else:
            out.append((m[0], m[1]))
    return out


def export(tok, out_path):
    spec = inspect(tok)
    tabs = unicode_tables()
    with open(out_path, "wb") as f:
        _write_header(f, spec, tabs)
        if spec["model_type"] == MODEL_BPE:
            vocab = spec["vocab"]
            write_u32(f, len(vocab))
            for tok_s, tid in vocab.items():
                write_u32(f, tid)
                f.write(struct.pack("<f", 0.0))
                write_bytes(f, tok_s.encode("utf-8"))
            merges = _norm_merges(spec["merges"])
            write_u32(f, len(merges))
            for a, b in merges:
                write_bytes(f, a.encode("utf-8"))
                write_bytes(f, b.encode("utf-8"))
        else:
            vocab = spec["vocab"]  # list of [piece, score]; id = index
            write_u32(f, len(vocab))
            for idx, (piece, score) in enumerate(vocab):
                write_u32(f, idx)
                f.write(struct.pack("<f", float(score)))
                write_bytes(f, piece.encode("utf-8"))
    return spec


def main():
    src, dst = sys.argv[1], sys.argv[2]
    tok = json.load(open(src))
    export(tok, dst)
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
