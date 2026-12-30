"""Wiring tests for scripts/bench_gguf_packed_lora.py.

unsloth/trl/datasets/transformers are replaced by fakes; torch.cuda is
stubbed on the real torch. These pin the benchmark's call contract —
the stock `FastLanguageModel` surface only, per the license rule — plus
the receipt shape and the SKIP paths. They do not prove a real run.

Run: python3 -m pytest tests/test_bench_gguf_packed_lora.py   (needs torch only)
"""
import json
import sys
import types
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import bench_gguf_packed_lora as b

ROWS = [{"prompt": "q one two", "response": "a three four"}]


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt,
                            return_dict, return_tensors):
        n = sum(len(m["content"].split()) for m in messages)
        return {"input_ids": torch.arange(n).unsqueeze(0)}


@pytest.fixture
def gpu_stack(monkeypatch):
    """Fake the external stack; CUDA reads as present with a named device."""
    log = []

    class Props:
        name = "FakeCard"
        total_memory = 15 * (1024 ** 3)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: Props())
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated",
                        lambda: int(9.5 * 1024 ** 3))

    class Model:
        pass

    class FastLanguageModel:
        @staticmethod
        def from_pretrained(**kw):
            log.append(("load", kw))
            return Model(), FakeTokenizer()

        @staticmethod
        def get_peft_model(model, **kw):
            log.append(("peft", kw))
            return model

    class TrainerCallback:
        pass

    class SFTTrainer:
        def __init__(self, **kw):
            log.append(("trainer", kw))
            self._callbacks = kw.get("callbacks", [])

        def train(self):
            log.append(("train",))
            # drive the step clock like a real 3-step run
            for cb in self._callbacks:
                for _ in range(3):
                    cb.on_step_end(None, None, None)

    fakes = {
        "unsloth": {"FastLanguageModel": FastLanguageModel},
        "datasets": {"Dataset": types.SimpleNamespace(from_list=list)},
        "trl": {"SFTConfig": lambda **kw: kw, "SFTTrainer": SFTTrainer},
        "transformers": {"TrainerCallback": TrainerCallback},
    }
    for name, attrs in fakes.items():
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**attrs))
    return log


def run_bench(log, tmp_path, tick=None):
    ticks = iter(tick or [float(i) for i in range(64)])
    clock = lambda: next(ticks)  # noqa: E731
    return b.run_benchmark(
        model_name="unsloth/Qwen4-35B-A3B-GGUF",
        gguf_file="UD-Q4_K_XL/x.gguf",
        corpus_rows=ROWS,
        seq_len=16, steps=3, grad_accum=4,
        offload_layers="auto", lora_mode="attention", seed=10815,
        out_dir=tmp_path, clock=clock)


def test_measured_run_pins_the_public_api_contract(gpu_stack, tmp_path):
    rec = run_bench(gpu_stack, tmp_path)
    assert rec["verdict"] == "MEASURED"
    by = {c[0]: c for c in gpu_stack}
    # packed GGUF, auto offload — the exact public kwargs, nothing vendored
    assert by["load"][1]["gguf_packed"] is True
    assert by["load"][1]["offload_layers"] == "auto"
    peft = by["peft"][1]
    assert sorted(peft["target_modules"]) == [
        "k_proj", "o_proj", "q_proj", "v_proj"]
    assert (peft["r"], peft["lora_alpha"]) == (32, 64)
    cfg = by["trainer"][1]["args"]
    assert (cfg["max_steps"], cfg["max_length"], cfg["packing"]) == (3, 16, False)

    # receipt: measured GPU identity from torch, not the profile label
    assert rec["gpu"]["name"] == "FakeCard"
    assert rec["gpu"]["total_vram_gib"] == 15.0
    legs = rec["legs"]
    assert set(legs) == {"load_model", "attach_lora", "train_steps"}
    ts = legs["train_steps"]
    assert ts["optimizer_steps"] == 3
    assert len(ts["per_step_seconds"]) == 3
    assert rec["memory"]["peak_vram_gib"] == 9.5
    assert "peak_rss_gib" in rec["memory"]


def test_per_step_wall_times_come_from_the_clock(gpu_stack, tmp_path):
    # clock reads: load 0->1, peft 1->2, train t0=2, steps end 5,7,12, end 12
    rec = run_bench(gpu_stack, tmp_path,
                    tick=[0.0, 1.0, 1.0, 2.0, 2.0, 5.0, 7.0, 12.0, 12.0])
    ts = rec["legs"]["train_steps"]
    assert ts["per_step_seconds"] == [3.0, 2.0, 5.0]
    assert ts["seconds"] == 10.0
    assert ts["step_p50_s"] == 3.0 and ts["step_max_s"] == 5.0
    assert rec["legs"]["load_model"]["seconds"] == 1.0
    assert rec["legs"]["attach_lora"]["seconds"] == 1.0


def test_no_cuda_records_a_skip_not_a_number(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    rec = run_bench([], tmp_path)
    assert rec["verdict"] == "SKIP"
    assert rec["gpu"]["available"] is False
    assert rec["legs"]["load_model"]["skipped"] == "no CUDA device"


def test_load_failure_is_a_skip_not_a_crash(gpu_stack, tmp_path, monkeypatch):
    def boom(**kw):
        raise RuntimeError("GGUF header corrupt")
    monkeypatch.setattr(
        sys.modules["unsloth"].FastLanguageModel, "from_pretrained",
        staticmethod(boom))
    rec = run_bench(gpu_stack, tmp_path)
    assert rec["verdict"] == "SKIP"
    assert "GGUF header corrupt" in rec["legs"]["load_model"]["skipped"]


def test_run_plan_reports_the_exact_run_shape(tmp_path):
    import argparse
    ns = argparse.Namespace(
        gpu_profile="16gb", model="m", gguf_file="g", corpus="c.jsonl",
        lora_mode="attention", seq_len=None, steps=None, grad_accum=None)
    plan = b.run_plan(ns)
    assert plan["schema"] == b.SCHEMA
    assert plan["flags"]["gguf_packed"] is True
    assert plan["flags"]["seq_len"] == 1024
    assert plan["legs"] == ["load_model", "attach_lora", "train_steps", "memory"]
    assert "LGPL-3.0" in plan["license_note"]


def test_main_plan_flag_prints_without_imports(capsys):
    rc = b.main(["--plan", "--gpu-profile", "128gb"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["kind"] == "plan"
    assert plan["flags"]["seq_len"] == 2048
    assert plan["gpu_profile"] == "128gb"


def test_main_requires_corpus_unless_plan(tmp_path):
    with pytest.raises(SystemExit):
        b.main(["--gpu-profile", "16gb", "--out", str(tmp_path)])


def test_main_writes_receipt_and_returns_measured(gpu_stack, tmp_path, capsys):
    corpus = tmp_path / "train.jsonl"
    corpus.write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    out = tmp_path / "bench"
    rc = b.main(["--gpu-profile", "16gb", "--corpus", str(corpus),
                 "--out", str(out), "--seq-len", "16", "--steps", "3"])
    assert rc == 0
    rec = json.loads((out / "receipt.json").read_text())
    assert rec["schema"] == b.SCHEMA
    assert rec["gpu_profile"] == "16gb"
    assert rec["verdict"] == "MEASURED"
    assert "MEASURED" in capsys.readouterr().out


def test_license_rule_stock_pip_line_only():
    """The install path is the unmodified upstream invocation — no vendored
    code, no patched packages, no local source trees."""
    assert b.PIP_INSTALL_ARGS[0] == "unsloth"
    assert all("==" not in p and not p.startswith(".") and "/" not in p
               for p in b.PIP_INSTALL_ARGS
               if not p.startswith("transformers") and not p.startswith("gguf"))
