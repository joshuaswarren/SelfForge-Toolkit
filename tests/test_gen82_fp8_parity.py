"""Use the repository codecs to build real FP8 payloads, not hardware measurements."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gen8_dataset_hygiene as hy
import quant_bilateral_codecs as codecs


def _case(device, fmt="mxfp8"):
    weights = np.arange(1024, dtype=np.float32).reshape(32, 32)
    blocks = getattr(codecs, fmt + "_encode")(weights)
    return {"task_id": "fp8-" + fmt, "device": device, "format": fmt, "shape": list(weights.shape),
            "input_sha256": hashlib.sha256(weights.tobytes()).hexdigest(),
            "codes_hex": blocks.codes.tobytes().hex(), "scales_hex": blocks.scales.tobytes().hex(),
            "ref_impl": "def parity_kernel(x): return (x * 19) + 31"}


def _check(tmp_path, m6, blackwell):
    def write(name, rows):
        path = tmp_path / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return str(path)

    mix = write("mix", [{"task_id": "fp8-mxfp8", "prompt": "a"}, {"prompt": "b"},
                        {"meta": {"task_id": "fp8-block_fp8"}, "prompt": "c"},
                        {"completion": "def another(t): return t*19+31"}])
    return hy.main(["--traces", mix, "--out-dir", str(tmp_path / "out"), "--fp8-parity",
                    write("m6.jsonl", m6), write("blackwell.jsonl", blackwell)])


def test_paired_fp8_cases_also_become_holdouts(tmp_path):
    m6 = [_case("m6"), _case("m6", "block_fp8")]
    blackwell = [_case("blackwell", "block_fp8"), _case("blackwell")]
    assert _check(tmp_path, m6, blackwell) == 1
    out = tmp_path / "out"
    assert json.loads((out / "clean.jsonl").read_text()) == {"prompt": "b"}
    report = json.loads((out / "report.json").read_text())
    assert report["fp8_parity"]["matched"] == 2
    assert report["benches"]["fp8-parity"]["hits"] == 3


@pytest.mark.parametrize("change", [{"shape": [16, 64]}, {"shape": [1024]}, {"scales_hex": "0000807f"},
                                    {"scales_hex": "000080bf"}, {"scales_hex": "0000"}])
def test_matching_invalid_block_payloads_do_not_count_as_parity(tmp_path, change):
    with pytest.raises(SystemExit) as stop:
        _check(tmp_path, [{**_case("m6", "block_fp8"), **change}],
               [{**_case("blackwell", "block_fp8"), **change}])
    assert stop.value.code == 2
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("mutation", ["empty", "unpaired", "duplicate", "device", "input_sha256", "shape",
                                     "codes_hex", "scales_hex", "nonfinite", "bad_size"])
def test_unverified_fp8_never_releases_a_mix(tmp_path, mutation):
    left, right = _case("m6"), _case("blackwell")
    m6, blackwell = [left], [right]
    if mutation == "empty":
        m6.clear()
        blackwell.clear()
    elif mutation == "unpaired":
        m6.append(_case("m6", "block_fp8"))
    elif mutation == "duplicate":
        blackwell.append(right)
    elif mutation == "device":
        right[mutation] = "m6"
    elif mutation == "input_sha256":
        right[mutation] = "a" * 64
    elif mutation == "shape":
        right[mutation] = [16, 64]
    elif mutation in ("codes_hex", "scales_hex"):
        right[mutation] = bytes([int(left[mutation][:2], 16) ^ 1]).hex() + left[mutation][2:]
    elif mutation == "nonfinite":
        left["codes_hex"] = right["codes_hex"] = "7f" + left["codes_hex"][2:]
    else:
        left["scales_hex"] = right["scales_hex"] = "00"
    with pytest.raises(SystemExit) as stop:
        _check(tmp_path, m6, blackwell)
    assert stop.value.code == 2
    assert not (tmp_path / "out").exists()
