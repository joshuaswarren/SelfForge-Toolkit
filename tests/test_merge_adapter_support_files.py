"""Unit tests for scripts/merge_adapter.py copy_base_support_files.

w71 review of d5dbd7a: the local-dir walk must apply the same allow-list
as the HF snapshot path — .bin/.gguf shards, .git and .cache internals
must never land in merged/.

Run: python3 -m pytest tests/test_merge_adapter_support_files.py
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from merge_adapter import copy_base_support_files

SUPPORT = ["preprocessor_config.json", "video_preprocessor_config.json",
           "processor_config.json", "configuration.json",
           "encoding_qwen4.py", "processing_qwen4.py",
           "qwen4_detector.py", "tokenization_qwen4.py",
           "tiktoken.model", "chat_template.jinja", "LICENSE.txt"]
NOISE = ["pytorch_model-00001-of-00003.bin", "pytorch_model.bin.index.json",
         "model-00001-of-00003.safetensors", "base.Q4_K_M.gguf",
         "optimizer.pt", "training_args.bin", "README.md",
         "requirements.in", "checkpoint-5.pt", "nested/notes.md"]


def _base(tmp_path, names, extra_dirs=()):
    src = tmp_path / "base"
    for n in names:
        f = src / n
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(n)
    for d in extra_dirs:
        f = src / d
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("noise")
    return src


def test_ordinary_base_copies_support_only(tmp_path):
    src = _base(tmp_path, SUPPORT + [
        "config.json", "generation_config.json",
        "model.safetensors.index.json", "model-00001-of-00003.safetensors"])
    (src / "tokenizer-compat").mkdir()
    (src / "tokenizer-compat" / "tokenizer_config.json").write_text("tc")
    out = tmp_path / "out"
    out.mkdir()
    (out / "tokenizer_config.json").write_text("KEEP")

    copied = copy_base_support_files(str(src), out)

    assert copied == len(SUPPORT) + 1
    for n in SUPPORT:
        assert (out / n).read_text() == n
    assert (out / "tokenizer-compat" / "tokenizer_config.json").exists()
    for n in ["config.json", "generation_config.json",
              "model.safetensors.index.json",
              "model-00001-of-00003.safetensors"]:
        assert not (out / n).exists()
    assert (out / "tokenizer_config.json").read_text() == "KEEP"


def test_noisy_base_copies_nothing_but_support(tmp_path):
    src = _base(tmp_path, ["preprocessor_config.json"] + NOISE,
                extra_dirs=[".git/config", ".git/hooks/x.py",
                            ".cache/huggingface/m.json"])
    out = tmp_path / "out"

    copied = copy_base_support_files(str(src), out)

    assert copied == 1
    copied_names = [f.relative_to(out).as_posix()
                    for f in out.rglob("*") if f.is_file()]
    assert copied_names == ["preprocessor_config.json"]


def test_existing_out_files_are_never_overwritten(tmp_path):
    src = _base(tmp_path, ["preprocessor_config.json", "new_config.json"])
    out = tmp_path / "out"
    out.mkdir()
    (out / "preprocessor_config.json").write_text("EXISTING")

    copied = copy_base_support_files(str(src), out)

    assert copied == 1
    assert (out / "preprocessor_config.json").read_text() == "EXISTING"
    assert (out / "new_config.json").read_text() == "new_config.json"
