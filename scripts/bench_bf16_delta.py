import argparse
import ctypes
import ctypes.util
import hashlib
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np

from bf16_delta import compress_delta, restore_delta


class Zstd:
    def __init__(self):
        name = ctypes.util.find_library("zstd")
        if not name:
            raise RuntimeError("benchmark needs an installed libzstd")
        self.lib = ctypes.CDLL(name)
        signatures = {
            "ZSTD_compressBound": ([ctypes.c_size_t], ctypes.c_size_t),
            "ZSTD_compress": ([ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int], ctypes.c_size_t),
            "ZSTD_decompress": ([ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t], ctypes.c_size_t),
            "ZSTD_isError": ([ctypes.c_size_t], ctypes.c_uint),
            "ZSTD_getErrorName": ([ctypes.c_size_t], ctypes.c_char_p),
            "ZSTD_versionString": ([], ctypes.c_char_p),
        }
        for function, (args, result) in signatures.items():
            getattr(self.lib, function).argtypes = args
            getattr(self.lib, function).restype = result

    def checked(self, size):
        if self.lib.ZSTD_isError(size):
            raise ValueError(self.lib.ZSTD_getErrorName(size).decode())
        return size

    def compress(self, data):
        output = ctypes.create_string_buffer(self.lib.ZSTD_compressBound(len(data)))
        size = self.checked(self.lib.ZSTD_compress(output, len(output), data, len(data), 3))
        return output.raw[:size]

    def restore(self, data, expected_size):
        output = ctypes.create_string_buffer(expected_size)
        size = self.checked(self.lib.ZSTD_decompress(output, len(output), data, len(data)))
        if size != expected_size:
            raise ValueError("unexpected zstd output length")
        return output.raw[:size]


def cases(words, seed):
    rng = np.random.default_rng(seed)
    floats = rng.standard_normal(words).astype("<f4")
    base_words = (floats.view("<u4") >> 16).astype("<u2")
    base = base_words.tobytes()
    ordered = np.where(base_words & 32768, ~base_words, base_words ^ 32768).astype(np.int32)
    yield "synthetic_unchanged", base, base
    for name, fraction in [("synthetic_rlvr_sparse", 0.01), ("synthetic_sft_small_ulp", 0.25)]:
        target = ordered.copy()
        changed = rng.random(words) < fraction
        target[changed] = np.clip(target[changed] + rng.choice([-3, -2, -1, 1, 2, 3], int(changed.sum())), 0, 65535)
        raw = np.where(target & 32768, target ^ 32768, ~target & 65535).astype("<u2").tobytes()
        yield name, base, raw
    yield "synthetic_unrelated", base, rng.integers(0, 65536, words, dtype="<u2").tobytes()


def measure(name, base, target, zstd, repeats, stripes, block_words):
    base_array = np.frombuffer(base, dtype=np.uint8)
    xor = np.bitwise_xor(base_array, np.frombuffer(target, dtype=np.uint8)).tobytes()
    compressed = {
        "raw_bf16": target,
        "xor_zstd": zstd.compress(xor),
        "ord16_rle": compress_delta(base, target, stripes=stripes, block_words=block_words),
    }
    restores = {
        "raw_bf16": lambda: memoryview(compressed["raw_bf16"]).tobytes(),
        "xor_zstd": lambda: np.bitwise_xor(base_array, np.frombuffer(zstd.restore(compressed["xor_zstd"], len(base)), dtype=np.uint8)).tobytes(),
        "ord16_rle": lambda: restore_delta(base, compressed["ord16_rle"]),
    }
    expected = hashlib.sha256(target).hexdigest()
    timings = {method: [] for method in restores}
    for restore in restores.values():
        if hashlib.sha256(restore()).hexdigest() != expected:
            raise AssertionError("warmup restore is not bit-exact")
    order = list(restores)
    for _ in range(repeats):
        for method in order + order[::-1]:
            start = time.perf_counter()
            restored = restores[method]()
            elapsed = time.perf_counter() - start
            if hashlib.sha256(restored).hexdigest() != expected:
                raise AssertionError(f"{method} restore is not bit-exact")
            timings[method].append(elapsed)
    return [{"case": name, "method": method, "input_bytes": len(target),
             "payload_bytes": len(data), "raw_over_payload_ratio": len(target) / len(data),
             "restore_seconds_median": statistics.median(timings[method]),
             "restore_mib_s": len(target) / 1048576 / statistics.median(timings[method]),
             "restore_seconds_samples": timings[method], "target_sha256": expected,
             "sha256_verified": True} for method, data in compressed.items()]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare BF16 delta restores in memory; does not run a trainer or server.")
    parser.add_argument("--words", type=int, default=1048576)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--stripes", type=int, default=32)
    parser.add_argument("--block-words", type=int, default=65536)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.words < 1 or args.repeats < 1 or bool(args.base) != bool(args.target):
        parser.error("positive words/repeats and either both or neither of base/target are required")
    zstd = Zstd()
    inputs = [("supplied_raw_bf16", args.base.read_bytes(), args.target.read_bytes())] if args.base else cases(args.words, args.seed)
    report = {"synthetic": args.base is None, "seed": args.seed, "python": platform.python_version(),
              "numpy": np.__version__, "architecture": platform.machine(), "cpu_count": os.cpu_count(),
              "load_before": os.getloadavg() if hasattr(os, "getloadavg") else None,
              "zstd": zstd.lib.ZSTD_versionString().decode(), "zstd_level": 3,
              "stripes": args.stripes, "block_words": args.block_words,
              "timing_scope": "In-memory, warmed, palindromic order. Codec includes base/target SHA-256 validation; baselines are hash-checked after timing. No disk/network/trainer time. CPU contention is uncontrolled.",
              "rows": []}
    for name, base, target in inputs:
        if not base or len(base) != len(target) or len(base) % 2:
            parser.error("benchmark inputs must be nonempty, even-sized, and equal in length")
        report["rows"].extend(measure(name, base, target, zstd, args.repeats, args.stripes, args.block_words))
    report["load_after"] = os.getloadavg() if hasattr(os, "getloadavg") else None
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        with args.out.open("x") as output:
            output.write(text)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
