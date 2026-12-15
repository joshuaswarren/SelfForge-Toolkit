#!/usr/bin/env python3
"""COS-878 regression test: the base-less GGUF audit
(verify_export.audit_gguf) flags a PLE metadata export whose hash
constants round-tripped through bf16 and passes one carrying the true
int64 constants.

Fixtures mirror the real artifacts: true constants from
Qwen/Qwen4-35B-A3B model-00033 (I64 tensors), corrupted values exactly
as parsed from the published SelfForge-35B-gen3.2-Q4_K_M.gguf metadata.

    python3 scripts/test_gguf_audit.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_export import audit_gguf, bf16_round_i64

TRUE_OFFSETS = [0, 10000019, 20000098, 30000201, 40000322, 50000461,
                60000602, 70000771, 80000960, 90001183, 100001412,
                110001659, 120001912, 130002173, 140002444, 150002747]
TRUE_SIZES = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141,
              10000169, 10000189, 10000223, 10000229, 10000247, 10000253,
              10000261, 10000271, 10000303, 10000339]
TRUE_MULTS = [23703573157769, 20109073645365, 8052911324071]
# exactly as shipped in gen3.2 metadata (parsed via HTTP range reads)
BAD_OFFSETS = [0, 10027008, 20054016, 30015488, 40108032, 50069504,
               60030976, 70254592, 80216064, 90177536, 100139008,
               110100480, 120061952, 130023424, 140509184, 149946368]
BAD_SIZES = [10027008] * 16
BAD_MULTS = [23639499997184, 20066087206912, 8040178778112]


def _write(path: Path, offsets, sizes, mults) -> None:
    import gguf
    # explicit UINT64 sub-type: plain add_array infers i32 and the
    # 45-bit multipliers overflow (the real gen3.2 metadata is u64)
    u64 = gguf.GGUFValueType.UINT64
    w = gguf.GGUFWriter(str(path), "qwen4exp")
    for k, vals in (("qwen4exp.ple.head_offsets", offsets),
                    ("qwen4exp.ple.head_vocab_sizes", sizes),
                    ("qwen4exp.ple.layer_multipliers", mults)):
        w.add_key_value(k, list(vals), gguf.GGUFValueType.ARRAY,
                        sub_type=u64)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def main() -> int:
    assert bf16_round_i64(10000019) == 10027008
    assert bf16_round_i64(23703573157769) == 23639499997184
    assert bf16_round_i64(0) == 0
    cases = [
        ("clean.gguf", TRUE_OFFSETS, TRUE_SIZES, TRUE_MULTS, False),
        ("corrupt.gguf", BAD_OFFSETS, BAD_SIZES, BAD_MULTS, True),
    ]
    for name, offsets, sizes, mults, expect_bad in cases:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / name
            _write(p, offsets, sizes, mults)
            errs = audit_gguf(p)
        assert bool(errs) == expect_bad, (name, errs)
        if expect_bad:
            assert any("head_vocab_sizes" in e for e in errs), errs
            assert all(e.startswith("BF16-GRID") for e in errs), errs
        print(f"{name}: {'FAIL flagged' if errs else 'PASS clean'} "
              f"({len(errs)} diagnostic(s))")
    print("test_gguf_audit: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
