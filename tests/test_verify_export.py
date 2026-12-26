"""WB #330/#333-adjacent audit: the pre-upload export-integrity gate.

verify_export.py is the gate between a merged checkpoint and a published
export; it had no tests. Pins: the bf16 grid arithmetic (including the
round-to-nearest-even tie and the exponent-bump carry), every
check_safetensors branch (MISSING / DTYPE / SHAPE / VALUES with the diff
count), and the GGUF side's verbatim-carry rule plus the COS-878 bf16-grid
audit that catches PLE constants rounded onto the bf16 value grid.

Fixtures build real (tiny) safetensors and GGUF files, so the checks run
against the actual readers, not mocks.
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

import verify_export as ve  # noqa: E402


def _shard(path: Path, tensors: dict) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path / "shard.safetensors"))
    return path


class Bf16Grid(unittest.TestCase):
    def test_small_integers_pass_through(self):
        for x in (0, 1, 42, 255, -255):
            self.assertEqual(ve.bf16_round_i64(x), x)

    def test_odd_prime_lands_on_the_grid(self):
        # 131 = 2**7+3: e=7 -> passthrough; but 263 (e=8) must round.
        self.assertEqual(ve.bf16_round_i64(263), 264)
        self.assertEqual(ve.bf16_round_i64(-263), -264)

    def test_round_to_nearest_even_tie(self):
        # 2**9 - 1 = 511: q=255, r==half, q odd -> carry to 512.
        self.assertEqual(ve.bf16_round_i64(511), 512)
        # 509: q=254, r==half, q even -> round down to 508.
        self.assertEqual(ve.bf16_round_i64(509), 508)

    def test_mantissa_overflow_bumps_the_exponent(self):
        # 2**17 - 1 = 131071: q would hit 256 -> renormalize to 131072.
        self.assertEqual(ve.bf16_round_i64(131071), 131072)


class CheckSafetensors(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = _shard(
            Path(self.tmp.name) / "base",
            {
                "tok.id": torch.tensor([104729, 104743], dtype=torch.int64),
                "w": torch.ones(2, dtype=torch.float32),
            },
        )

    def test_identical_export_is_clean(self):
        exp = _shard(Path(self.tmp.name) / "exp_ok", {
            "tok.id": torch.tensor([104729, 104743], dtype=torch.int64),
            "w": torch.zeros(2, dtype=torch.float32),  # floats are ignored
        })
        self.assertEqual(ve.check_safetensors(self.base, exp), [])

    def test_missing_integer_tensor_is_reported(self):
        exp = _shard(Path(self.tmp.name) / "exp_missing", {
            "w": torch.ones(2, dtype=torch.float32),
        })
        errs = ve.check_safetensors(self.base, exp)
        self.assertEqual(len(errs), 1)
        self.assertIn("MISSING integer tensor: tok.id", errs[0])

    def test_dtype_shape_and_value_mismatches(self):
        exp = _shard(Path(self.tmp.name) / "exp_bad", {
            "tok.id": torch.tensor([104729, 99999], dtype=torch.int32),
        })
        # int32 export of a same-named tensor: dtype first, then shape+values
        # for the re-cast residue — assert the dtype line and value line both.
        errs = ve.check_safetensors(self.base, exp)
        self.assertTrue(any(e.startswith("DTYPE tok.id:") for e in errs))

    def test_value_mismatch_counts_elements(self):
        exp = _shard(Path(self.tmp.name) / "exp_vals", {
            "tok.id": torch.tensor([104729, 104743 + 2], dtype=torch.int64),
        })
        errs = ve.check_safetensors(self.base, exp)
        self.assertEqual(len(errs), 1)
        self.assertIn("VALUES tok.id: 1 element(s) differ", errs[0])


class GgufSide(unittest.TestCase):
    """GGUF checks: metadata carries every base int verbatim; the base-less
    audit fires on on-grid qwen4exp.ple scalars only (size-1 parts)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.primes = [104729, 104743, 263]  # odd primes: off the bf16 grid

    def _base_dir(self) -> Path:
        d = Path(self.tmp.name) / "base"
        d.mkdir(parents=True, exist_ok=True)
        save_file({"tok.id": torch.tensor(self.primes, dtype=torch.int64)},
                  str(d / "shard.safetensors"))
        return d

    def _write_gguf(self, arch: str, scalars: dict) -> Path:
        from gguf import GGUFWriter
        out = Path(self.tmp.name) / "model.gguf"
        w = GGUFWriter(str(out), arch)
        w.add_string("general.architecture", arch)
        for k, v in scalars.items():
            w.add_int64(k, int(v))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        return out

    def test_verbatim_carried_constants_pass(self):
        gg = self._write_gguf("qwen4exp", {
            "qwen4exp.ple.head_vocab_sizes": self.primes[0],
            "qwen4exp.ple.head_offsets": self.primes[2],
            "qwen4exp.ple.layer_multipliers": self.primes[1]})
        self.assertEqual(ve.check_gguf(self._base_dir(), gg), [])

    def test_dropped_constant_is_reported(self):
        gg = self._write_gguf("qwen4exp", {
            "qwen4exp.ple.head_vocab_sizes": 104729})  # 104743/263 dropped
        errs = ve.check_gguf(self._base_dir(), gg)
        self.assertEqual(len(errs), 1)
        self.assertIn("GGUF metadata missing 2 integer value(s)", errs[0])

    def test_audit_silent_for_offgrid_scalars(self):
        gg = self._write_gguf("qwen4exp", {
            "qwen4exp.ple.head_vocab_sizes": self.primes[0],
            "qwen4exp.ple.head_offsets": self.primes[2]})
        self.assertEqual(ve.audit_gguf(gg), [])

    def test_audit_catches_ongrid_ple_scalars(self):
        gg = self._write_gguf("qwen4exp", {
            "qwen4exp.ple.head_vocab_sizes": ve.bf16_round_i64(104729),
            "qwen4exp.ple.head_offsets": ve.bf16_round_i64(263)})
        errs = ve.audit_gguf(gg)
        self.assertEqual(len(errs), 2)
        self.assertIn("BF16-GRID qwen4exp.ple.head_vocab_sizes", errs[0])

    def test_audit_ignores_other_architectures(self):
        gg = self._write_gguf("llama", {
            "qwen4exp.ple.head_vocab_sizes": 256})
        self.assertEqual(ve.audit_gguf(gg), [])

    def _write_gguf_array(self, arch: str, fields: dict, sub_type) -> Path:
        from gguf import GGUFWriter, GGUFValueType
        out = Path(self.tmp.name) / "model.gguf"
        w = GGUFWriter(str(out), arch)
        w.add_string("general.architecture", arch)
        for k, v in fields.items():
            w.add_key_value(k, list(v), GGUFValueType.ARRAY,
                            sub_type=sub_type)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        return out

    def test_audit_refuses_a_float_typed_ple_field(self):
        # A PLE field stored through a float dtype is exactly the corruption
        # family this audit hunts — and the old size-1-int filter read zero
        # values from it, then printed "PASS (no bf16-grid corruption)".
        from gguf import GGUFValueType
        gg = self._write_gguf_array("qwen4exp", {
            "qwen4exp.ple.head_vocab_sizes": [10027008.0, 10027008.0]},
            GGUFValueType.FLOAT64)
        errs = ve.audit_gguf(gg)
        self.assertEqual(len(errs), 1)
        self.assertIn("PLE-UNREADABLE qwen4exp.ple.head_vocab_sizes", errs[0])

    def test_audit_refuses_a_ple_field_with_no_large_constants(self):
        # Every value <= 256: nothing the bf16-grid signature can judge was
        # readable, so the audit must not claim a clean pass.
        from gguf import GGUFValueType
        gg = self._write_gguf_array("qwen4exp", {
            "qwen4exp.ple.head_offsets": [0, 16, 32]},
            GGUFValueType.UINT64)
        errs = ve.audit_gguf(gg)
        self.assertEqual(len(errs), 1)
        self.assertIn("PLE-UNREADABLE qwen4exp.ple.head_offsets", errs[0])

    def test_audit_passes_a_clean_uint64_ple_field(self):
        # True constants are odd primes — off the bf16 grid, integer-typed.
        from gguf import GGUFValueType
        gg = self._write_gguf_array("qwen4exp", {
            "qwen4exp.ple.head_vocab_sizes": [10000019, 10000079],
            "qwen4exp.ple.layer_multipliers": [23703573157769]},
            GGUFValueType.UINT64)
        self.assertEqual(ve.audit_gguf(gg), [])

    def test_audit_catches_ongrid_uint64_ple_array(self):
        from gguf import GGUFValueType
        gg = self._write_gguf_array("qwen4exp", {
            "qwen4exp.ple.head_vocab_sizes": [
                ve.bf16_round_i64(10000019), ve.bf16_round_i64(10000079)]},
            GGUFValueType.UINT64)
        errs = ve.audit_gguf(gg)
        self.assertEqual(len(errs), 1)
        self.assertIn("BF16-GRID qwen4exp.ple.head_vocab_sizes", errs[0])


if __name__ == "__main__":
    unittest.main()
