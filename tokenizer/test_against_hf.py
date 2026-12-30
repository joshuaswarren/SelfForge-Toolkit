#!/usr/bin/env python3
"""Bit-exact parity test: ftok CLI vs HF tokenizers (+ libtoks).

Self-contained: compiles tokenizer/ftok_cli.c + fast_tokenizer.c with cc
into a temp dir if needed, exports .ftok binaries via
export_tokenizer.py when missing, and skips any model whose HF
tokenizer.json is not in the local cache. Uses the CLI's `records`
batch mode (one process per model). Exits nonzero on any mismatch.

When `import toks` (Apache-2.0 actual-computer/toks) is available it
becomes a second, ~150x faster oracle: all random texts are compared
three ways (ftok/HF/libtoks) and a bulk leg encodes every .py under
tokenizer/ + scripts/ through ftok and libtoks, with the first 256 KiB
also checked against HF. Without libtoks the suite is unchanged (HF
oracle only) and the bulk leg stops at the same 256 KiB budget.
"""
import glob
import os
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def _build_ftok(workdir):
    if os.path.exists("/tmp/ftok"):
        return "/tmp/ftok"
    bin_path = os.path.join(workdir, "ftok")
    cc = os.environ.get("CC", "cc")
    subprocess.run([cc, "-O2", "-std=c11", "-pthread", "-o", bin_path,
                    os.path.join(HERE, "fast_tokenizer.c"),
                    os.path.join(HERE, "ftok_cli.c")], check=True)
    return bin_path


def _export_ftok(tok_json, cache_dir, tag):
    out = os.path.join(cache_dir, f"{tag}.ftok")
    if not os.path.exists(out):
        subprocess.run([sys.executable,
                        os.path.join(HERE, "export_tokenizer.py"),
                        tok_json, out], check=True)
    return out


TESTS = [
    "Hello world",
    "Hello, world! This is a test.",
    "The quick brown fox jumps over the lazy dog.",
    "  leading and trailing  ",
    "a  b   c",
    "don't can't it's 'tis 're 've 'm 'll 'd 'S 'T",
    "123 456 7890 3.14159",
    "Hello\nworld\n\nfoo",
    "punctuation!!! ??? ...",
    "café naïve résumé",
    "日本語のテキストです",
    "emoji 😀🎉🚀 test",
    "mixed AaBbCc 123 !@# $%^",
    "<|im_start|>hello<|im_end|>",
    "line1\r\nline2\r\n\r\nline3",
    "tab\there",
    "  multiple   spaces   everywhere  ",
    "UPPER lower MiXeD",
    "a" * 200,
    "word " * 100,
    "\u00e9\u0301 combining marks",
    "𝕏𝕐𝕑 exotic unicode",
    "trailing space ",
    "  leading space",
    "\n\n\nonly newlines\n\n\n",
    "numbers 0123456789",
    "special <0x41> literal",
    # long combining-mark runs: regression for the quadratic NFC
    # reorder/compose path (was ~6s/45s/60s at these sizes, now ~0.5s)
    "e" + "́" * 20000,
    "a" + ("̣̂" * 20000),
    "a" + ("̧̇" * 20000),
    "x" + "̃" * 80000,
    "̧̣̂" * 20000,
    # starter + mark + starter: a ccc==0 char composes only with an
    # ADJACENT starter; intervening marks block it (w71 NFC differential)
    "き" + "́" + "゙",          # composed char + marks (reorder/compose check)
    "가" + "́" + "ᆨ",          # Hangul LV + mark + T jamo: blocked, stays split
    "가" + "ᆨ",               # same pair adjacent: composes to 각
    "ଅ" + "́" + "ଡ଼",          # Oriya letter + mark + letter
    "ଅଡ଼",                   # Oriya adjacent sequence check
    "ᄀ" + "́" + "ᅡ",          # Hangul L + mark + V jamo: blocked
    "ᄀ" + "ᅡ",               # adjacent: composes to 가
]


def _ftok_batch(ftok_bin, ftok_model, texts):
    blob = b"".join(struct.pack("<I", len(t.encode())) + t.encode()
                    for t in texts)
    p = subprocess.run([ftok_bin, "records", ftok_model], input=blob,
                       capture_output=True)
    if p.returncode != 0:
        return None
    lines = p.stdout.decode().splitlines()
    out = [[int(x) for x in ln.split()] if ln.strip() else []
           for ln in lines]
    # a trailing empty-ids record prints as a blank line that
    # splitlines() may drop; pad defensively (callers compare lengths)
    return out


def _libtoks(tok_json):
    try:
        import toks
    except ImportError:
        return None
    try:
        return toks.Tokenizer.from_file(tok_json)
    except Exception:
        return None


def _bulk_texts():
    # Repo source files: multi-KB real text with the unicode/scripts mix
    # the random pool cannot synthesize. Cheap only because the libtoks
    # oracle is ~150x the HF path; capped through HF for cross-check.
    files = sorted(glob.glob(os.path.join(HERE, "*.py")) +
                   glob.glob(os.path.join(HERE, "..", "scripts", "*.py")))
    out = []
    for f in files:
        try:
            out.append(open(f, encoding="utf-8", errors="replace").read())
        except OSError:
            pass
    return [t for t in out if t.strip()]


def run_model(name, tok_json, ftok_bin, ftok_model, n_random=4000):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok_json)
    lt = _libtoks(tok_json)
    tests = list(TESTS)
    import random
    import string
    rng = random.Random(42)
    # ASCII-ish pool plus a Unicode-heavy pool: combining marks, rare
    # scripts, Hangul jamo/syllables, emoji ZWJ sequences, RI flags,
    # special-token literals and whitespace runs.
    alpha = (string.ascii_letters + string.digits +
             " \n\t.,!?'-()[]{}<>@#$%^&*é日😀\r\n_+=;:'\"/\\|`~")
    uni_pool = (
        list(alpha) +
        ["\u0301", "\u0300", "\u20d0", "\uFE0F", "\u200d", "\u00ad",
         "\u2028", "\u0085", "\U0001f1fa", "\U0001f1f8",
         "\u1100", "\u1161", "\u11a8", "\uac00", "\uac01",
         "\u4e2d", "\u6587", "\u05d0", "\u0644", "\u0e01",
         "\U00010400", "\U0001d400", "\U000e0001",
         "</s>", "<unk>", "<s>", "<|im_end|>", "<|im_start|>",
         "<pad>", "<extra_id_0>", "<0x41>", "  ", "\n\n",
         "\u0301\u0300", "e\u0301", "\u00e9", "\u2126", "\u212b"])
    for _ in range(n_random):
        if rng.random() < 0.5:
            tests.append("".join(rng.choice(alpha)
                                 for _ in range(rng.randint(1, 120))))
        else:
            tests.append("".join(rng.choice(uni_pool)
                                 for _ in range(rng.randint(1, 60))))
    fts = _ftok_batch(ftok_bin, ftok_model, tests)
    if fts is None or len(fts) != len(tests):
        print(f"{name}: FATAL ftok batch failed")
        return len(tests)
    fails = 0
    for i, t in enumerate(tests):
        h = tok.encode(t, add_special_tokens=False).ids
        if fts[i] != h:
            fails += 1
            if fails <= 5:
                print(f"  MISMATCH #{i} {name!r}: {t[:60]!r}")
                print(f"    hf : {h[:40]}")
                print(f"    ft : {fts[i][:40]}")
        if lt is not None:
            lid = lt.encode(t)
            if lid != h:
                fails += 1
                if fails <= 5:
                    print(f"  ORACLE-DIFF #{i} {name!r}: {t[:60]!r}")
                    print(f"    hf : {h[:40]}")
                    print(f"    lt : {lid[:40]}")
    bulk = _bulk_texts()
    ftb = _ftok_batch(ftok_bin, ftok_model, bulk)
    if ftb is None or len(ftb) != len(bulk):
        print(f"{name}: FATAL ftok bulk batch failed")
        return len(tests) + len(bulk)
    rfails = fails
    # Every file is checked against at least one oracle: libtoks when
    # present, else HF while its byte budget lasts. HF also cross-checks
    # libtoks on the first hf_budget bytes so a libtoks-specific bug is
    # seen as an oracle diff, not an ftok failure.
    hf_budget = 262144
    checked = 0
    for i, t in enumerate(bulk):
        ok = True
        lid = lt.encode(t) if lt is not None else None
        h = None
        if hf_budget > 0 or lt is None:
            if hf_budget <= 0 and lt is None:
                break  # no oracle left for this file
            h = tok.encode(t, add_special_tokens=False).ids
            hf_budget -= len(t.encode())
        if lid is not None:
            ok = ftb[i] == lid
            if h is not None and lid != h:
                fails += 1
                if fails <= 5:
                    print(f"  BULK ORACLE-DIFF #{i} {name!r}")
        elif h is not None:
            ok = ftb[i] == h
        if not ok:
            fails += 1
            if fails <= 5:
                print(f"  BULK MISMATCH #{i} {name!r}: {len(t)} chars")
        checked += 1
    bfails = fails - rfails
    print(f"{name}: {len(tests)-rfails}/{len(tests)} random exact, "
          f"{checked-bfails}/{checked} bulk exact "
          f"({checked}/{len(bulk)} files), "
          f"oracle={'libtoks+hf' if lt else 'hf'}")
    return fails


def main():
    workdir = tempfile.mkdtemp(prefix="ftok-test-")
    ftok_bin = _build_ftok(workdir)
    models_dir = os.path.join(workdir, "models")
    os.makedirs(models_dir, exist_ok=True)

    hub = os.path.expanduser("~/.cache/huggingface/hub")
    cands = {
        "qwen35": glob.glob(os.path.join(
            hub, "models--mlx-community--Qwen3.5-2B-4bit", "snapshots", "*",
            "tokenizer.json")),
        "t5tiny": glob.glob(os.path.join(
            hub, "models--hf-internal-testing--tiny-random-T5ForConditionalGeneration",
            "snapshots", "*", "tokenizer.json")),
        "llama": glob.glob(os.path.join(
            hub, "models--hf-internal-testing--llama-tokenizer",
            "snapshots", "*", "tokenizer.json")),
        "qwen4": glob.glob(os.path.join(
            hub, "models--Qwen--Qwen4-35B-A3B", "snapshots", "*",
            "tokenizer-compat", "tokenizer.json")),
    }
    total = 0
    ran = 0
    for name, paths in cands.items():
        if not paths:
            print(f"{name}: SKIP (no HF tokenizer.json in cache)")
            continue
        tok_json = paths[0]
        ftok_model = _export_ftok(tok_json, models_dir, name)
        total += run_model(name, tok_json, ftok_bin, ftok_model)
        ran += 1
    if not ran:
        print("no models available; nothing tested")
        return 0
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
