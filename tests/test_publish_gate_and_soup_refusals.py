"""OptBench-Apple publish-gate pins + TIES-soup refusal pins.

Two Gen-8.1-adjacent surfaces had no direct tests:

- publish_optbench_apple.run_publish: the fail-closed staging gate. The
  hub is a lazy, injectable callable, so these pins exercise the real
  gate order with the export/validation results faked at the module
  seam: dry-run stages ephemerally and never uploads; a successful
  upload calls the uploader exactly once with the staging dir; a failed
  validation refuses and reports the reason; a hub error surfaces in
  the receipt (ok=False) instead of a traceback; no --upload means
  "not requested".
- adapter_soup_lab validators: empty soup, shape/dtype mismatches,
  non-float tensor drift, non-finite values, weight count/negativity/
  zero-sum, a missing lora_B twin, an all-non-LoRA dict, and the
  swudi empty-task-vector refusal.
"""

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


publish = _load("publish_optbench_apple")
soup = _load("adapter_soup_lab")


class PublishGate(unittest.TestCase):
    def setUp(self):
        self.export_ok = {"validation_ok": True, "rows": 44}
        self.check_ok = {"ok": True, "rows": 44}
        p_export = mock.patch.object(
            publish.hf_export, "export_hf_dataset", return_value=self.export_ok)
        p_check = mock.patch.object(
            publish.hf_export, "validate_public_jsonl",
            return_value=self.check_ok)
        p_export.start()
        p_check.start()
        self.addCleanup(p_export.stop)
        self.addCleanup(p_check.stop)
        self.staged: list[Path] = []

        def record(stage):
            self.staged.append(Path(stage))
            return self.export_ok

        p_record = mock.patch.object(
            publish.hf_export, "export_hf_dataset", side_effect=record)
        p_record.start()
        self.addCleanup(p_record.stop)

    def test_dry_run_ephemeral_and_upload_skipped(self):
        called = []
        receipt = publish.run_publish(
            "exports/x", dry_run=True, upload=True,
            uploader=lambda f, r: called.append(f) or "url")
        self.assertTrue(receipt["ok"])
        self.assertEqual(receipt["staging"], "ephemeral")
        self.assertEqual(receipt["upload"],
                         {"status": "skipped", "reason": "dry-run"})
        self.assertFalse(called)

    def test_successful_upload_calls_uploader_once_with_staging(self):
        called = []
        receipt = publish.run_publish(
            "exports/x", upload=True,
            uploader=lambda f, r: (called.append(f), f"{r}@1")[1])
        self.assertEqual(len(called), 1)
        self.assertEqual(called[0], Path("exports/x"))
        self.assertEqual(receipt["upload"]["status"], "uploaded")
        self.assertEqual(receipt["upload"]["commit_url"],
                         "joshuaswarren/OptBench-Apple@1")
        self.assertTrue(receipt["ok"])

    def test_failed_validation_refuses_upload_with_reason(self):
        mock.patch.object(
            publish.hf_export, "validate_public_jsonl",
            return_value={"ok": False, "first_bad_row": 7}).start()
        self.addCleanup(mock.patch.stopall)
        receipt = publish.run_publish("exports/x", upload=True,
                                      uploader=lambda f, r: "url")
        self.assertFalse(receipt["ok"])
        self.assertEqual(receipt["upload"],
                         {"status": "skipped", "reason": "validation failed"})

    def test_hub_error_surfaces_in_receipt_and_fails_the_gate(self):
        def boom(folder, repo):
            raise RuntimeError("hub 507")
        receipt = publish.run_publish("exports/x", upload=True, uploader=boom)
        self.assertFalse(receipt["ok"])
        self.assertEqual(receipt["upload"]["status"], "error")
        self.assertIn("hub 507", receipt["upload"]["error"])

    def test_upload_without_request_reports_not_requested(self):
        receipt = publish.run_publish("exports/x", upload=False,
                                      uploader=lambda f, r: "url")
        self.assertEqual(receipt["upload"],
                         {"status": "skipped", "reason": "not requested"})


class SoupSchemaRefusals(unittest.TestCase):
    def test_empty_soup(self):
        with self.assertRaisesRegex(ValueError, "at least one state dict"):
            soup._validate_same_schema([])

    def test_shape_mismatch(self):
        a = {"w": torch.ones(2, 2)}
        b = {"w": torch.ones(3, 3)}
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            soup._validate_same_schema([a, b])

    def test_dtype_mismatch(self):
        a = {"w": torch.ones(2, dtype=torch.float32)}
        b = {"w": torch.ones(2, dtype=torch.float64)}
        with self.assertRaisesRegex(ValueError, "dtype mismatch"):
            soup._validate_same_schema([a, b])

    def test_non_float_tensor_that_differs_refuses(self):
        a = {"ids": torch.tensor([1, 2])}
        b = {"ids": torch.tensor([1, 3])}
        with self.assertRaisesRegex(ValueError, "non-float tensor differs"):
            soup._validate_same_schema([a, b])

    def test_non_finite_values_refuse(self):
        a = {"w": torch.ones(2)}
        b = {"w": torch.tensor([1.0, float("nan")])}
        with self.assertRaisesRegex(ValueError, "non-finite"):
            soup._validate_same_schema([a, b])

    def test_matching_non_float_tensors_pass_and_return_keys(self):
        a = {"ids": torch.tensor([1, 2]), "w": torch.ones(2)}
        # the validator returns the first dict's key list on success
        self.assertEqual(soup._validate_same_schema([a, a.copy()]),
                         ["ids", "w"])


class WeightNormalization(unittest.TestCase):
    def test_wrong_count(self):
        with self.assertRaisesRegex(ValueError, "Expected 3 weights, got 2"):
            soup._normalize_weights([1.0, 1.0], 3)

    def test_negative_and_nonfinite_weights_refuse(self):
        with self.assertRaisesRegex(ValueError, "finite and >= 0"):
            soup._normalize_weights([1.0, -0.5], 2)
        with self.assertRaisesRegex(ValueError, "finite and >= 0"):
            soup._normalize_weights([1.0, float("inf")], 2)

    def test_all_zero_weights_refuse(self):
        with self.assertRaisesRegex(ValueError, "Sum of weights must be > 0"):
            soup._normalize_weights([0.0, 0.0], 2)


class LoRAPairWalk(unittest.TestCase):
    def test_missing_twin_refuses_with_key_name(self):
        sd = {"base.lora_A.down": torch.ones(2, 2)}
        with self.assertRaisesRegex(ValueError, "Missing matching lora_B"):
            soup._lora_pairs(sd)

    def test_no_pairs_refuses(self):
        with self.assertRaisesRegex(ValueError, "No .lora_A. / .lora_B."):
            soup._lora_pairs({"w": torch.ones(2)})


class SwudiRefusal(unittest.TestCase):
    def test_empty_task_vectors_refuse(self):
        with self.assertRaisesRegex(ValueError,
                                    "swudi requires at least one"):
            soup.swudi_normal_equations([])


if __name__ == "__main__":
    unittest.main()


class BoolAsNumberAndBpbRefusals(unittest.TestCase):
    """The guards accepted bools (float(True) is 1.0: a config that wrote
    w_hq: true silently meant 'ignore the HQ model', weights [True, False]
    scaled a model by its truthiness, density true meant 'keep all'), and
    beats_all raised a bare TypeError when an evaluator wrote 'n/a'."""

    def test_moe_soup_rejects_bool_weight(self):
        moe = _load("moe_soup")
        hq = {"w": torch.nn.functional.normalize(torch.randn(8), dim=0)}
        with self.assertRaisesRegex(ValueError, "w_hq must be a finite number"):
            moe._check_weight(True)
        with self.assertRaisesRegex(ValueError, "w_hq must be a finite number"):
            moe.soup_state_dicts(hq, hq, w_hq=True)
        # the real knobs still merge (w_hq 1.0 is bit-exact: 1*x + 0*x == x)
        out = moe.soup_state_dicts(hq, hq, w_hq=1.0)
        self.assertTrue(torch.equal(out["w"], hq["w"]))

    def test_beats_all_names_the_non_numeric_bpb(self):
        moe = _load("moe_soup")
        with self.assertRaisesRegex(ValueError, r"candidate BPB for 'code' must be a number, got 'n/a'"):
            moe.beats_all({"code": "n/a"}, {"hq": {"code": 1.0}})
        with self.assertRaisesRegex(ValueError, r"hq BPB for 'code' must be a number"):
            moe.beats_all({"code": 1.0}, {"hq": {"code": True}})
        with self.assertRaisesRegex(ValueError, r"candidate BPB for 'code' must be a number, got True"):
            moe.beats_all({"code": True}, {"hq": {"code": 1.0}})
        # non-finite numbers stay on the nonfinite path, not the refusal
        report = moe.beats_all({"code": float("nan")}, {"hq": {"code": 1.0}})
        self.assertFalse(report["ok"])
        self.assertIn(("candidate", "code"), report["nonfinite"])

    def test_soup_lab_rejects_bool_weights_density_and_w_sft(self):
        with self.assertRaisesRegex(ValueError, "Weights must be numbers, not bools"):
            soup._normalize_weights([True, False], 2)
        with self.assertRaisesRegex(ValueError, "density must be in"):
            soup._trim_tensor(torch.randn(16), True)
        with self.assertRaisesRegex(ValueError, "w_sft must be in"):
            soup.concat_lora_soup({}, {}, w_sft=True)
        # the real knobs still merge
        self.assertEqual(soup._normalize_weights([0.8, 0.2], 2), [0.8, 0.2])
        self.assertEqual(soup._trim_tensor(torch.randn(16), 1.0).numel(), 16)


class PublishGateRowContent(unittest.TestCase):
    """The gate read check["ok"] but never the row count: a syntactically
    valid export with 0 rows validated ok=True and the uploader shipped an
    empty benchmark with a passing receipt. A missing validation_ok also
    defaulted to True — a shape change read as a pass."""

    def _publish(self, export, check, **kw):
        with mock.patch.object(publish.hf_export, "export_hf_dataset", return_value=export), \
             mock.patch.object(publish.hf_export, "validate_public_jsonl", return_value=check):
            return publish.run_publish("exports/x", upload=True, **kw)

    def test_zero_rows_refuses_upload_with_named_refusal(self):
        receipt = self._publish({"validation_ok": True, "rows": 44},
                                {"ok": True, "rows": 0})
        self.assertFalse(receipt["ok"])
        self.assertIn("0 rows", receipt["refusal"])
        self.assertEqual(receipt["upload"], {"status": "skipped", "reason": "validation failed"})

    def test_missing_validation_ok_refuses_to_guess(self):
        receipt = self._publish({"rows": 44}, {"ok": True, "rows": 44})
        self.assertFalse(receipt["ok"])
        self.assertIn("no validation_ok", receipt["refusal"])

    def test_non_integer_rows_refuse(self):
        for bad in ("44", True, None):
            receipt = self._publish({"validation_ok": True, "rows": 44},
                                    {"ok": True, "rows": bad})
            self.assertFalse(receipt["ok"], bad)
            self.assertIn("rows", receipt["refusal"])

    def test_rows_from_the_validation_seal_pass_the_gate(self):
        calls = []
        receipt = self._publish({"validation_ok": True, "rows": 44},
                                {"ok": True, "rows": 44},
                                uploader=lambda stage, repo: calls.append(stage) or "u/1")
        self.assertTrue(receipt["ok"])
        self.assertIsNone(receipt["refusal"])
        self.assertEqual(receipt["upload"]["status"], "uploaded")
        self.assertEqual(len(calls), 1)
