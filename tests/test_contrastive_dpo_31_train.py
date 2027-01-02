"""Tests for Goal G44: 31-pair contrastive DPO dataset loader, training loop,
and pass@1 delta receipt emission in scripts/preference_train.py.

Run: python3 -m pytest tests/test_contrastive_dpo_31_train.py
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import types
from pathlib import Path

import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import preference_train as t


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_pair(idx: int, *, task_id: str | None = None,
               chosen_text: str | None = None,
               rejected_text: str | None = None,
               split: str | None = None,
               include_hashes: bool = True) -> dict:
    tid = task_id or f"oa-pub-{idx + 1:03d}"
    chosen = chosen_text if chosen_text is not None else f"good kernel_{idx:02d} fast pass"
    rejected = rejected_text if rejected_text is not None else f"bad kernel_{idx:02d} slow fail"
    meta = {
        "chosen_run": "gen8-35b",
        "chosen_turn": 2,
        "chosen_verdict": "pass",
        "chosen_speedup": 1.4,
        "rejected_run": "gen8-12b",
        "rejected_turn": 1,
        "rejected_verdict": "fail",
        "rejected_reason": "numeric_mismatch",
        "failure_signature": "numeric_mismatch",
        "pass_at_1_gap": True,
    }
    if include_hashes:
        meta["chosen_sha256"] = _sha256_text(chosen)
        meta["rejected_sha256"] = _sha256_text(rejected)
    if split is not None:
        meta["split"] = split
    return {
        "schema": "selfforge/contrastive-dpo-pair/v1",
        "pair_id": f"{tid}:retry:{idx:02d}",
        "pair_index": idx,
        "task_id": tid,
        "benchmark": "optbench_apple",
        "family": f"apple_op_{idx:02d}",
        "contrast_source": "retry_self_repair",
        "messages": [
            {"role": "system", "content": "Write a verified kernel."},
            {"role": "user", "content": f"Optimize operator family_{idx:02d}."},
        ],
        "chosen": [{"role": "assistant", "content": chosen}],
        "rejected": [{"role": "assistant", "content": rejected}],
        "meta": meta,
    }


def _make_31_pairs() -> list[dict]:
    return [_make_pair(i) for i in range(31)]


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


class _DeterministicTokenizer:
    """Deterministic word-to-id tokenizer with distinct tokens for good/bad."""

    eos_token_id = 999

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}

    def _tok_id(self, word: str) -> int:
        if word not in self._vocab:
            self._vocab[word] = len(self._vocab) + 1
        return self._vocab[word]

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict:
        return {"input_ids": [self._tok_id(w) for w in text.split()]}

    def apply_chat_template(self, messages, tokenize: bool,
                            add_generation_prompt: bool) -> str:
        assert tokenize is False and add_generation_prompt is True
        return " ".join(m["content"] for m in messages) + " <|im|>"

    def save_pretrained(self, path: Path) -> None:
        (Path(path) / "tokenizer.json").write_text("{}", encoding="utf-8")


class _TinyLM(torch.nn.Module):
    """Real autograd LM initialized with a fixed seed for deterministic DPO."""

    def __init__(self, vocab: int = 1024, dim: int = 16, seed: int = 7) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.emb = torch.nn.Embedding(vocab, dim)
        self.head = torch.nn.Linear(dim, vocab)
        with torch.no_grad():
            self.emb.weight.copy_(torch.randn(vocab, dim, generator=gen) * 0.1)
            self.head.weight.copy_(torch.randn(vocab, dim, generator=gen) * 0.1)
            self.head.bias.zero_()

    def forward(self, input_ids: torch.Tensor):
        return types.SimpleNamespace(logits=self.head(self.emb(input_ids)))


@pytest.fixture
def dpo_harness(monkeypatch):
    calls: list[tuple] = []

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(path, torch_dtype=None):
            calls.append(("load", path))
            m = _TinyLM()
            m.save_pretrained = lambda d: (
                Path(d).mkdir(parents=True, exist_ok=True),
                (Path(d) / "adapter_model.safetensors").write_text("weights"),
            )
            return m

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(path):
            return _DeterministicTokenizer()

    class FakeLoraConfig:
        def __init__(self, r, lora_alpha, target_modules):
            self.r = r
            self.lora_alpha = lora_alpha
            self.target_modules = target_modules

    def fake_get_peft_model(model, cfg):
        calls.append(("peft", cfg.r, cfg.lora_alpha, cfg.target_modules))
        return model

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoModelForCausalLM=FakeAutoModel,
        AutoTokenizer=FakeAutoTokenizer,
    ))
    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(
        LoraConfig=FakeLoraConfig,
        get_peft_model=fake_get_peft_model,
    ))
    return calls


# ------------------------------------------------ 31-pair dataset loader tests

def test_load_contrastive_dpo_31_loads_jsonl_json_and_yaml(tmp_path):
    rows = _make_31_pairs()
    jsonl_path = _write_jsonl(tmp_path / "dpo31.jsonl", rows)
    json_path = tmp_path / "dpo31.json"
    json_path.write_text(json.dumps({
        "schema": "selfforge/contrastive-dpo-31/v1",
        "pair_count": 31,
        "pairs": rows,
    }), encoding="utf-8")
    yaml_path = tmp_path / "dpo31.yaml"
    yaml_path.write_text(yaml.safe_dump({
        "schema": "selfforge/contrastive-dpo-31/v1",
        "pair_count": 31,
        "pairs": rows,
    }), encoding="utf-8")

    for path in (jsonl_path, json_path, yaml_path):
        loaded = t.load_contrastive_dpo_31(path)
        assert loaded["pair_count"] == 31
        assert len(loaded["pairs"]) == 31
        assert loaded["sha256"] == t.sha256_file(path)
        assert loaded["coverage"]["unique_tasks"] == 31
        assert loaded["coverage"]["unique_families"] == 31
        assert loaded["coverage"]["pass_at_1_gap_pairs"] == 31
        assert loaded["pairs"][0]["pair_id"] == "oa-pub-001:retry:00"
        assert loaded["pairs"][0]["task_id"] == "oa-pub-001"
        assert loaded["pairs"][0]["prompt_is_messages"] is True


def test_load_contrastive_dpo_31_accepts_flat_31_pairs(tmp_path):
    rows = [
        {"prompt": f"opt {i}", "chosen": f"fast {i}", "rejected": f"slow {i}"}
        for i in range(31)
    ]
    path = _write_jsonl(tmp_path / "flat31.jsonl", rows)
    loaded = t.load_contrastive_dpo_31(path)
    assert loaded["pair_count"] == 31
    assert loaded["pairs"][30]["prompt_is_messages"] is False
    assert loaded["pairs"][30]["pair_index"] == 30


@pytest.mark.parametrize("count", [0, 30, 32])
def test_load_contrastive_dpo_31_rejects_wrong_pair_count(tmp_path, count):
    rows = [_make_pair(i) for i in range(count)]
    path = _write_jsonl(tmp_path / f"dpo_{count}.jsonl", rows)
    with pytest.raises(ValueError, match="31"):
        t.load_contrastive_dpo_31(path)


def test_load_contrastive_dpo_31_rejects_identical_chosen_and_rejected(tmp_path):
    rows = _make_31_pairs()
    rows[5] = _make_pair(5, chosen_text="same code", rejected_text="same code")
    path = _write_jsonl(tmp_path / "dup_side.jsonl", rows)
    with pytest.raises(ValueError, match="distinct"):
        t.load_contrastive_dpo_31(path)


def test_load_contrastive_dpo_31_rejects_duplicate_pair_id(tmp_path):
    rows = _make_31_pairs()
    rows[10]["pair_id"] = rows[0]["pair_id"]
    path = _write_jsonl(tmp_path / "dup_id.jsonl", rows)
    with pytest.raises(ValueError, match="duplicate pair_id"):
        t.load_contrastive_dpo_31(path)


@pytest.mark.parametrize("bad_task_id", [
    "v5-hld-001", "v5-cfm-002", "apl-hld-003", "apl-knw-004", "canary-005",
])
def test_load_contrastive_dpo_31_refuses_heldout_contamination(tmp_path, bad_task_id):
    rows = _make_31_pairs()
    rows[3] = _make_pair(3, task_id=bad_task_id)
    path = _write_jsonl(tmp_path / "leak.jsonl", rows)
    with pytest.raises(ValueError, match="held-out|contaminated|forbidden"):
        t.load_contrastive_dpo_31(path)


def test_load_contrastive_dpo_31_refuses_non_public_split(tmp_path):
    rows = _make_31_pairs()
    rows[2] = _make_pair(2, split="heldout")
    path = _write_jsonl(tmp_path / "bad_split.jsonl", rows)
    with pytest.raises(ValueError, match="split"):
        t.load_contrastive_dpo_31(path)


def test_load_contrastive_dpo_31_refuses_tampered_sha256(tmp_path):
    rows = _make_31_pairs()
    rows[0]["meta"]["chosen_sha256"] = "0" * 64
    path = _write_jsonl(tmp_path / "tampered.jsonl", rows)
    with pytest.raises(ValueError, match="sha256"):
        t.load_contrastive_dpo_31(path)


def test_load_contrastive_dpo_31_refuses_non_finite_json(tmp_path):
    rows = _make_31_pairs()
    raw_lines = [json.dumps(r) for r in rows]
    raw_lines[0] = raw_lines[0].replace("1.4", "NaN")
    path = tmp_path / "nan.jsonl"
    path.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite|NaN"):
        t.load_contrastive_dpo_31(path)


# ------------------------------------------- paired OptBench pass@1 & McNemar

def test_compute_paired_pass_at_1_computes_delta_and_mcnemar(tmp_path):
    base_rows = [{"task_id": f"v5-hld-{i:03d}", "passed": i < 10} for i in range(20)]
    post_rows = [{"task_id": f"v5-hld-{i:03d}", "passed": i < 16} for i in range(20)]
    base_path = _write_jsonl(tmp_path / "base.jsonl", base_rows)
    post_path = _write_jsonl(tmp_path / "post.jsonl", post_rows)

    res = t.compute_paired_pass_at_1(
        base_path, post_path, train_task_ids={f"oa-pub-{i:03d}" for i in range(1, 32)}
    )
    assert res["measured"] is True
    assert res["tasks_evaluated"] == 20
    assert res["baseline_passed"] == 10
    assert res["post_passed"] == 16
    assert res["baseline_pass_at_1"] == pytest.approx(0.5)
    assert res["post_pass_at_1"] == pytest.approx(0.8)
    assert res["pass_at_1_delta"] == pytest.approx(0.3)
    assert res["mcnemar_b_gain"] == 6
    assert res["mcnemar_c_regression"] == 0
    assert res["mcnemar_p_value"] == pytest.approx(2 / 64)
    assert res["train_eval_overlap_count"] == 0


def test_compute_paired_pass_at_1_refuses_train_eval_overlap(tmp_path):
    base_rows = [{"task_id": "oa-pub-001", "verdict": "fail"}]
    post_rows = [{"task_id": "oa-pub-001", "verdict": "pass"}]
    base_path = _write_jsonl(tmp_path / "base.jsonl", base_rows)
    post_path = _write_jsonl(tmp_path / "post.jsonl", post_rows)
    with pytest.raises(ValueError, match="overlap"):
        t.compute_paired_pass_at_1(base_path, post_path, train_task_ids={"oa-pub-001"})


# ------------------------------------------- end-to-end 31-pair DPO training

def test_main_contrastive_dpo_31_loads_trains_and_emits_receipt(dpo_harness, tmp_path):
    dataset = _write_jsonl(tmp_path / "dpo31.jsonl", _make_31_pairs())
    out = tmp_path / "run_dpo31"
    rc = t.main([
        "--model", "fake/gemma-4-12b-it",
        "--dataset-31", str(dataset),
        "--out", str(out),
        "--objective", "dpo",
        "--lora", "6",
        "--target-modules", "q_proj,o_proj",
        "--lr", "5e-2",
        "--epochs", "3",
        "--grad-accum", "1",
        "--device", "cpu",
        "--seed", "42",
    ])
    assert rc == 0

    # Verify LoRA target modules wired without k_proj
    assert ("peft", 6, 12, ["q_proj", "o_proj"]) in dpo_harness

    receipt_path = out / "pass_at_1_delta_receipt.json"
    assert receipt_path.exists()
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["schema"] == "selfforge/contrastive-dpo-pass-at-1-receipt/v1"
    assert receipt["dataset"]["pair_count"] == 31
    assert receipt["dataset"]["encoded_count"] == 31
    assert receipt["dataset"]["sha256"] == t.sha256_file(dataset)
    assert receipt["training"]["lora_r"] == 6
    assert receipt["training"]["target_modules"] == ["q_proj", "o_proj"]
    assert math.isfinite(receipt["training"]["initial_loss"])
    assert math.isfinite(receipt["training"]["final_loss"])
    assert receipt["training"]["final_loss"] < receipt["training"]["initial_loss"]

    pw = receipt["pairwise_contrastive_eval"]
    assert pw["pairs_evaluated"] == 31
    assert len(pw["per_pair"]) == 31
    assert pw["post_preference_pass_at_1"] > pw["pre_preference_pass_at_1"]
    assert pw["preference_pass_at_1_delta"] > 0.0
    assert pw["post_mean_dpo_logratio_margin"] > 0.0

    summary = receipt["pass_at_1_delta_summary"]
    assert summary["metric_source"] == "pending_optbench_eval"
    assert summary["delta"] is None
    assert summary["lift_observed"] is False
    assert summary["pairwise_preference_delta"] == pytest.approx(pw["preference_pass_at_1_delta"])
    assert summary["pairwise_lift_observed"] is True
    assert receipt["status"] == "pending"
    assert receipt["real_training_run"] is False
    assert receipt["pending_reason"]
    assert receipt["tested_commit"] == t.resolve_tested_commit()
    assert receipt["base_checksum"] is None
    assert receipt["adapter_checksum"] == t.compute_artifact_checksum(out / "adapter")
    assert receipt["per_task_results"] == []
    assert receipt["optbench_pass_at_1"]["status"] == "pending"
    assert receipt["dataset"]["holdout_overlap"]["optbench_holdout_overlap"] == 0
    assert receipt["dataset"]["holdout_overlap"]["canary_holdout_overlap"] == 0

    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["pairs_in"] == 31
    assert report["encoded"] == 31
    assert report["pass_at_1_receipt"]["sha256"] == t.sha256_file(receipt_path)
    assert report["pass_at_1_receipt"]["status"] == "pending"


def test_main_contrastive_dpo_31_with_paired_optbench_eval_receipt(dpo_harness, tmp_path):
    dataset = _write_jsonl(tmp_path / "dpo31.jsonl", _make_31_pairs())
    base_dir = tmp_path / "base_model"
    base_dir.mkdir()
    (base_dir / "config.json").write_text('{"model_type":"gemma4"}', encoding="utf-8")
    (base_dir / "model.safetensors").write_text("base-weights", encoding="utf-8")
    base_eval = _write_jsonl(
        tmp_path / "base_eval.jsonl",
        [{"task_id": f"v5-hld-{i:03d}", "verdict": "pass" if i < 5 else "fail"}
         for i in range(10)],
    )
    post_eval = _write_jsonl(
        tmp_path / "post_eval.jsonl",
        [{"task_id": f"v5-hld-{i:03d}", "verdict": "pass" if i < 8 else "fail"}
         for i in range(10)],
    )
    receipt_out = tmp_path / "custom_receipt.json"
    out_dir = tmp_path / "run_eval"
    rc = t.main([
        "--model", str(base_dir),
        "--dataset-31", str(dataset),
        "--baseline-eval", str(base_eval),
        "--post-eval", str(post_eval),
        "--receipt-out", str(receipt_out),
        "--out", str(out_dir),
        "--lr", "1e-2",
        "--epochs", "1",
        "--grad-accum", "1",
        "--device", "cpu",
        "--require-lift",
    ])
    assert rc == 0
    receipt = json.loads(receipt_out.read_text(encoding="utf-8"))
    ob = receipt["optbench_pass_at_1"]
    assert ob["measured"] is True
    assert ob["status"] == "pass"
    assert ob["tasks_evaluated"] == 10
    assert ob["pass_at_1_delta"] == pytest.approx(0.3)
    assert ob["train_eval_overlap_count"] == 0
    assert receipt["tested_commit"] == t.resolve_tested_commit()
    assert receipt["base_checksum"] == t.compute_artifact_checksum(base_dir)
    assert receipt["adapter_checksum"] == t.compute_artifact_checksum(out_dir / "adapter")
    assert receipt["real_training_run"] is True
    assert receipt["pending_reason"] is None
    assert len(receipt["per_task_results"]) == 10
    assert receipt["per_task_results"] == ob["per_task"]
    assert receipt["pass_at_1_delta_summary"]["metric_source"] == "optbench_paired_eval"
    assert receipt["pass_at_1_delta_summary"]["delta"] == pytest.approx(0.3)
    assert receipt["pass_at_1_delta_summary"]["lift_observed"] is True
    assert receipt["status"] == "pass"


def test_main_contrastive_dpo_31_records_no_lift_as_fail_and_gates(dpo_harness, tmp_path):
    dataset = _write_jsonl(tmp_path / "dpo31.jsonl", _make_31_pairs())
    base_eval = _write_jsonl(
        tmp_path / "base_eval.jsonl",
        [{"task_id": f"v5-hld-{i:03d}", "passed": i < 5} for i in range(10)],
    )
    post_eval = _write_jsonl(
        tmp_path / "post_eval.jsonl",
        [{"task_id": f"v5-hld-{i:03d}", "passed": i < 5} for i in range(10)],
    )
    out = tmp_path / "run_nolift"
    rc = t.main([
        "--model", "fake/gemma-4-12b-it",
        "--dataset-31", str(dataset),
        "--baseline-eval", str(base_eval),
        "--post-eval", str(post_eval),
        "--out", str(out),
        "--epochs", "1",
        "--grad-accum", "1",
        "--device", "cpu",
        "--require-lift",
    ])
    assert rc == 44
    receipt = json.loads((out / "pass_at_1_delta_receipt.json").read_text(encoding="utf-8"))
    assert receipt["pass_at_1_delta_summary"]["delta"] == pytest.approx(0.0)
    assert receipt["pass_at_1_delta_summary"]["lift_observed"] is False
    assert receipt["status"] == "fail_no_lift"


def test_main_contrastive_dpo_31_fails_closed_on_30_pairs(dpo_harness, tmp_path):
    dataset = _write_jsonl(tmp_path / "dpo30.jsonl", _make_31_pairs()[:30])
    out = tmp_path / "run_30"
    rc = t.main([
        "--model", "fake/gemma-4-12b-it",
        "--dataset-31", str(dataset),
        "--out", str(out),
        "--device", "cpu",
    ])
    assert rc == 44
    assert not (out / "pass_at_1_delta_receipt.json").exists()
    assert dpo_harness == []  # failed before loading any model weights


def test_load_contrastive_dpo_31_refuses_conflicting_task_id_and_split(tmp_path):
    rows = _make_31_pairs()
    rows[0]["meta"]["task_id"] = "v5-hld-001"
    p1 = _write_jsonl(tmp_path / "conflict_tid.jsonl", rows)
    with pytest.raises(ValueError, match="conflicting task_id"):
        t.load_contrastive_dpo_31(p1)

    rows2 = _make_31_pairs()
    rows2[0]["split"] = "public"
    rows2[0]["meta"]["split"] = "heldout"
    p2 = _write_jsonl(tmp_path / "conflict_split.jsonl", rows2)
    with pytest.raises(ValueError, match="conflicting split"):
        t.load_contrastive_dpo_31(p2)


def test_compute_paired_pass_at_1_refuses_same_file_and_errored_never_passes(tmp_path):
    base_rows = [
        {"task_id": "v5-hld-001", "verdict": "error"},
        {"task_id": "v5-hld-002", "verdict": "skipped"},
    ]
    post_rows = [
        {"task_id": "v5-hld-001", "verdict": "pass"},
        {"task_id": "v5-hld-002", "verdict": "error"},
    ]
    p_base = _write_jsonl(tmp_path / "b.jsonl", base_rows)
    p_post = _write_jsonl(tmp_path / "p.jsonl", post_rows)
    with pytest.raises(ValueError, match="same file"):
        t.compute_paired_pass_at_1(p_base, p_base)
    res = t.compute_paired_pass_at_1(p_base, p_post)
    assert res["baseline_passed"] == 0
    assert res["post_passed"] == 1
    assert res["pass_at_1_delta"] == pytest.approx(0.5)


def test_main_contrastive_dpo_31_scores_frozen_ref_once_across_epochs(
    dpo_harness, monkeypatch, tmp_path
):
    dataset = _write_jsonl(tmp_path / "dpo31.jsonl", _make_31_pairs())
    orig_forward = _TinyLM.forward
    ref_calls = 0

    def counting_forward(self, input_ids):
        nonlocal ref_calls
        if not any(p.requires_grad for p in self.parameters()):
            ref_calls += 1
        return orig_forward(self, input_ids)

    monkeypatch.setattr(_TinyLM, "forward", counting_forward)
    rc = t.main([
        "--model", "fake/gemma-4-12b-it",
        "--dataset-31", str(dataset),
        "--out", str(tmp_path / "run_refcache"),
        "--epochs", "3",
        "--grad-accum", "1",
        "--device", "cpu",
    ])
    assert rc == 0
    assert ref_calls == 62  # 31 pairs x 2 sides, cached across pre-eval, 3 epochs, post-eval


def test_parse_target_modules():
    assert t.parse_target_modules("all-linear") == "all-linear"
    assert t.parse_target_modules("q_proj, o_proj") == ["q_proj", "o_proj"]
    assert t.parse_target_modules(r".*\.(q_proj|o_proj)$") == r".*\.(q_proj|o_proj)$"
    with pytest.raises(ValueError):
        t.parse_target_modules("   ")


def test_load_contrastive_dpo_31_refuses_whitespace_padded_heldout_task_id(tmp_path):
    rows = _make_31_pairs()
    rows[4] = _make_pair(4, task_id=" v5-hld-001")
    path = _write_jsonl(tmp_path / "padded_leak.jsonl", rows)
    with pytest.raises(ValueError, match="held-out|forbidden"):
        t.load_contrastive_dpo_31(path)


def test_load_contrastive_dpo_31_refuses_non_dict_meta_and_malformed_yaml(dpo_harness, tmp_path):
    rows = _make_31_pairs()
    rows[0]["meta"] = "corrupted"
    bad_meta = _write_jsonl(tmp_path / "bad_meta.jsonl", rows)
    with pytest.raises(ValueError, match="meta"):
        t.load_contrastive_dpo_31(bad_meta)

    bad_yaml = tmp_path / "broken.yaml"
    bad_yaml.write_text("pairs:\n  - [unterminated\n", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML"):
        t.load_contrastive_dpo_31(bad_yaml)
    rc = t.main([
        "--model", "fake/gemma-4-12b-it",
        "--dataset-31", str(bad_yaml),
        "--out", str(tmp_path / "run_bad_yaml"),
        "--device", "cpu",
    ])
    assert rc == 44
    assert dpo_harness == []

    dup_yaml = tmp_path / "dup.yaml"
    dup_yaml.write_text("pair_count: 31\npair_count: 31\npairs: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        t.load_contrastive_dpo_31(dup_yaml)


def test_load_contrastive_dpo_31_verifies_bundle_dataset_sha256(tmp_path):
    rows = _make_31_pairs()
    canonical = json.dumps(
        rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    valid_sha = _sha256_text(canonical)
    bundle = {
        "schema": "selfforge/contrastive-dpo-31-dataset/v1",
        "pair_count": 31,
        "target_pair_count": 31,
        "pairs": rows,
        "dataset_sha256": valid_sha,
    }
    good_path = tmp_path / "bundle_ok.json"
    good_path.write_text(json.dumps(bundle), encoding="utf-8")
    assert t.load_contrastive_dpo_31(good_path)["pair_count"] == 31

    tampered = dict(bundle, dataset_sha256="0" * 64)
    bad_path = tmp_path / "bundle_bad.json"
    bad_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="dataset_sha256"):
        t.load_contrastive_dpo_31(bad_path)


def test_compute_paired_pass_at_1_accepts_eval_heldout_pass_field_and_rejects_bad_json(tmp_path):
    base_rows = [{"eval_id": f"v5-hld-{i:03d}", "pass": i < 2} for i in range(4)]
    post_rows = [{"eval_id": f"v5-hld-{i:03d}", "pass": i < 3} for i in range(4)]
    base_path = _write_jsonl(tmp_path / "eh_base.jsonl", base_rows)
    post_path = _write_jsonl(tmp_path / "eh_post.jsonl", post_rows)
    res = t.compute_paired_pass_at_1(base_path, post_path)
    assert res["baseline_passed"] == 2
    assert res["post_passed"] == 3
    assert res["pass_at_1_delta"] == pytest.approx(0.25)

    bad_json = tmp_path / "scalar.json"
    bad_json.write_text("42\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected list"):
        t.compute_paired_pass_at_1(bad_json, post_path)


def test_main_corpus_require_lift_overlap_and_receipt_collision(dpo_harness, tmp_path):
    rows = _make_31_pairs()[:12]
    corpus = _write_jsonl(tmp_path / "corpus.jsonl", rows)

    # --corpus + --require-lift without paired eval emits a pending receipt and fails closed (44)
    out_lift = tmp_path / "run_corpus_lift"
    rc = t.main([
        "--model", "fake/gemma-4-12b-it",
        "--corpus", str(corpus),
        "--out", str(out_lift),
        "--lr", "5e-2",
        "--epochs", "3",
        "--grad-accum", "1",
        "--device", "cpu",
        "--require-lift",
    ])
    assert rc == 44
    pending_receipt = json.loads((out_lift / "pass_at_1_delta_receipt.json").read_text(encoding="utf-8"))
    assert pending_receipt["status"] == "pending"
    assert pending_receipt["real_training_run"] is False

    # --corpus + paired eval refuses train/eval task_id overlap
    overlap_base = _write_jsonl(tmp_path / "ov_b.jsonl", [{"task_id": "oa-pub-001", "pass": False}])
    overlap_post = _write_jsonl(tmp_path / "ov_p.jsonl", [{"task_id": "oa-pub-001", "pass": True}])
    dpo_harness.clear()
    rc_ov = t.main([
        "--model", "fake/gemma-4-12b-it",
        "--corpus", str(corpus),
        "--baseline-eval", str(overlap_base),
        "--post-eval", str(overlap_post),
        "--out", str(tmp_path / "run_overlap"),
        "--device", "cpu",
    ])
    assert rc_ov == 44
    assert dpo_harness == []

    # --receipt-out colliding with <out>/report.json fails closed before loading model
    out_col = tmp_path / "run_col"
    rc_col = t.main([
        "--model", "fake/gemma-4-12b-it",
        "--corpus", str(corpus),
        "--out", str(out_col),
        "--receipt-out", str(out_col / "report.json"),
        "--device", "cpu",
    ])
    assert rc_col == 44
    assert dpo_harness == []


def test_load_contrastive_dpo_31_proves_zero_overlap_with_optbench_and_canary_holdouts(tmp_path):
    import heldout_math
    import optbench_apple_heldout as apple_h
    import optbench_v5h as v5h

    dataset = _write_jsonl(tmp_path / "clean31.jsonl", _make_31_pairs())
    canary_rows = [
        {"id": f"canary-{i:02d}", "prompt": f"Implement deterministic canary task {i} using unique sentinel"}
        for i in range(1, 51)
    ]
    canary_file = _write_jsonl(tmp_path / "canary50.jsonl", canary_rows)

    loaded = t.load_contrastive_dpo_31(dataset, canary_path=canary_file)
    assert loaded["pair_count"] == 31
    assert len(loaded["pairs"]) == 31
    for p in loaded["pairs"]:
        assert p["chosen"].strip()
        assert p["rejected"].strip()
        assert p["chosen"].strip() != p["rejected"].strip()

    loaded_ids = {p["task_id"].lower() for p in loaded["pairs"] if p["task_id"]}
    optbench_holdout_ids = (
        {task.task_id.lower() for task in v5h.load_tasks_v5h()}
        | {task.task_id.lower() for task in apple_h.load_tasks_apple()}
        | {k["id"].lower() for k in apple_h.APPLE_KNOWLEDGE}
        | {task.task_id.lower() for task in heldout_math.load_heldout_math()}
    )
    canary_ids = {f"canary-{i:02d}" for i in range(1, 51)}
    assert loaded_ids.isdisjoint(optbench_holdout_ids)
    assert loaded_ids.isdisjoint(canary_ids)
    assert loaded["holdout_overlap"]["optbench_holdout_overlap"] == 0
    assert loaded["holdout_overlap"]["canary_holdout_overlap"] == 0
    assert loaded["holdout_overlap"]["canary_bench_checked"] is True
    assert {"optbench-v5h", "optbench-apple-heldout", "heldout-math", "coding-canary-50"} <= set(
        loaded["holdout_overlap"]["checked_benches"]
    )


@pytest.mark.parametrize("bad_field,bad_val", [
    ("task_id", "oa-cfm-001"),
    ("task_id", "hm-001"),
    ("task_id", "canary-01"),
    ("task_id", "canary_50"),
    ("split", "held_out_expansion"),
    ("split", "apple_held_out"),
    ("split", "coding_canary_50"),
    ("benchmark", "optbench-v5h"),
    ("benchmark", "optbench_apple_heldout"),
    ("benchmark", "coding_canary_50"),
])
def test_load_contrastive_dpo_31_refuses_all_optbench_and_canary_holdout_markers(
    tmp_path, bad_field, bad_val
):
    rows = _make_31_pairs()
    if bad_field == "task_id":
        rows[7] = _make_pair(7, task_id=bad_val)
    elif bad_field == "split":
        rows[7] = _make_pair(7, split=bad_val)
    else:
        rows[7]["benchmark"] = bad_val
    path = _write_jsonl(tmp_path / f"bad_{bad_field}.jsonl", rows)
    with pytest.raises(ValueError, match="held-out|forbidden|contamination|split|benchmark"):
        t.load_contrastive_dpo_31(path)


def test_load_contrastive_dpo_31_refuses_embedded_optbench_and_canary_content_leaks(tmp_path):
    import optbench_apple_heldout as apple_h
    import optbench_v5h as v5h

    # 1. Embedded Canary task ID inside prompt text (even with a public task_id)
    rows_canary_id = _make_31_pairs()
    rows_canary_id[0]["messages"][1]["content"] = "Solve canary-17 from the coding canary suite."
    with pytest.raises(ValueError, match="canary|forbidden"):
        t.load_contrastive_dpo_31(_write_jsonl(tmp_path / "canary_text.jsonl", rows_canary_id))

    # 2. Real OptBench-v5h spec content leak in prompt
    v5h_task = v5h.load_tasks_v5h()[0]
    rows_v5h_spec = _make_31_pairs()
    rows_v5h_spec[1]["messages"][1]["content"] = v5h_task.spec
    with pytest.raises(ValueError, match="contamination|optbench-v5h"):
        t.load_contrastive_dpo_31(_write_jsonl(tmp_path / "v5h_spec.jsonl", rows_v5h_spec))

    # 3. Real OptBench-Apple held-out knowledge question leak
    apple_q = apple_h.APPLE_KNOWLEDGE[0]["question"]
    rows_apple_q = _make_31_pairs()
    rows_apple_q[2]["messages"][1]["content"] = apple_q
    with pytest.raises(ValueError, match="contamination|optbench-apple-heldout"):
        t.load_contrastive_dpo_31(_write_jsonl(tmp_path / "apple_q.jsonl", rows_apple_q))

    # 4. External Canary-50 prompt content leak caught via canary_path
    canary_prompt = (
        "Write a pure Python function to compute the exact balanced ternary "
        "representation of any signed integer with deterministic edge handling."
    )
    canary_file = _write_jsonl(
        tmp_path / "canary.jsonl",
        [{"id": "canary-01", "prompt": canary_prompt}],
    )
    rows_canary_text = _make_31_pairs()
    rows_canary_text[3]["messages"][1]["content"] = canary_prompt
    with pytest.raises(ValueError, match="contamination|coding-canary-50"):
        t.load_contrastive_dpo_31(
            _write_jsonl(tmp_path / "canary_leak.jsonl", rows_canary_text),
            canary_path=canary_file,
        )


def test_main_refuses_mismatched_base_checksum_and_accepts_explicit_commit_and_checksum(
    dpo_harness, tmp_path
):
    dataset = _write_jsonl(tmp_path / "dpo31.jsonl", _make_31_pairs())
    base_dir = tmp_path / "local_base"
    base_dir.mkdir()
    (base_dir / "weights.bin").write_bytes(b"real-base-weights")

    # Wrong --base-checksum against local base dir fails closed before loading weights
    rc_bad = t.main([
        "--model", str(base_dir),
        "--base-checksum", "0" * 64,
        "--dataset-31", str(dataset),
        "--out", str(tmp_path / "run_bad_sha"),
        "--device", "cpu",
    ])
    assert rc_bad == 44
    assert dpo_harness == []

    # Explicit --tested-commit and --base-checksum on remote model ID
    explicit_commit = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
    explicit_base_sha = "f" * 64
    base_eval = _write_jsonl(
        tmp_path / "b.jsonl", [{"task_id": "v5-hld-001", "passed": False}]
    )
    post_eval = _write_jsonl(
        tmp_path / "p.jsonl", [{"task_id": "v5-hld-001", "passed": True}]
    )
    out_ok = tmp_path / "run_explicit"
    rc_ok = t.main([
        "--model", "google/gemma-4-12B-it",
        "--tested-commit", explicit_commit,
        "--base-checksum", explicit_base_sha,
        "--dataset-31", str(dataset),
        "--baseline-eval", str(base_eval),
        "--post-eval", str(post_eval),
        "--out", str(out_ok),
        "--epochs", "1",
        "--grad-accum", "1",
        "--device", "cpu",
        "--require-lift",
    ])
    assert rc_ok == 0
    receipt = json.loads((out_ok / "pass_at_1_delta_receipt.json").read_text(encoding="utf-8"))
    assert receipt["tested_commit"] == explicit_commit
    assert receipt["base_checksum"] == explicit_base_sha
    assert receipt["adapter_checksum"] == t.compute_artifact_checksum(out_ok / "adapter")
    assert receipt["per_task_results"] == [{
        "task_id": "v5-hld-001",
        "baseline_passed": False,
        "post_passed": True,
        "transition": "gain",
    }]
    assert receipt["status"] == "pass"


def test_committed_g44_pass_at_1_receipt_is_valid_and_honestly_pending():
    repo_root = Path(__file__).resolve().parent.parent
    receipt_path = repo_root / "data" / "receipts" / "g44_contrastive_dpo_31_pass_at_1_receipt.json"
    assert receipt_path.is_file()
    raw = receipt_path.read_text(encoding="utf-8")
    for forbidden in ("/home/", "/Users/", "/tmp/"):
        assert forbidden not in raw
    receipt = t._strict_json_loads(raw)
    t._assert_finite_tree(receipt, "committed_receipt")
    assert receipt["schema"] == t.PASS_AT_1_RECEIPT_SCHEMA
    assert receipt["goal"] == "G44"
    assert receipt["status"] == "pending"
    assert receipt["real_training_run"] is False
    assert isinstance(receipt["pending_reason"], str) and receipt["pending_reason"].strip()
    assert receipt["base_checksum"] is None
    assert receipt["adapter_checksum"] is None
    assert receipt["per_task_results"] == []
    assert receipt["optbench_pass_at_1"]["measured"] is False
    assert receipt["optbench_pass_at_1"]["status"] == "pending"
    assert "k_proj" not in receipt["training"]["target_modules"]
    assert receipt["training"]["target_modules"] == ["q_proj", "o_proj"]

    built = t.build_pending_pass_at_1_receipt(
        pending_reason="waiting for 12B DPO run",
        tested_commit="0123456789abcdef0123456789abcdef01234567",
        model="google/gemma-4-12B-it",
        lora_r=6,
        target_modules=["q_proj", "o_proj"],
    )
    assert built["status"] == "pending"
    assert built["real_training_run"] is False
    assert built["tested_commit"] == "0123456789abcdef0123456789abcdef01234567"
    assert built["base_checksum"] is None
    assert built["adapter_checksum"] is None
    assert built["per_task_results"] == []


def test_compute_paired_pass_at_1_rejects_incomplete_and_mismatched_comparisons(
    dpo_harness, tmp_path
):
    # 1. Missing task in post eval (incomplete post set)
    base_full = _write_jsonl(
        tmp_path / "base_full.jsonl",
        [{"task_id": f"v5-hld-{i:03d}", "passed": i < 2} for i in range(5)],
    )
    post_short = _write_jsonl(
        tmp_path / "post_short.jsonl",
        [{"task_id": f"v5-hld-{i:03d}", "passed": True} for i in range(4)],
    )
    with pytest.raises(ValueError, match="task sets differ"):
        t.compute_paired_pass_at_1(base_full, post_short)

    # CLI refuses incomplete paired eval before loading any model weights
    dataset = _write_jsonl(tmp_path / "dpo31.jsonl", _make_31_pairs())
    rc_short = t.main([
        "--model", "fake/gemma-4-12b-it",
        "--dataset-31", str(dataset),
        "--baseline-eval", str(base_full),
        "--post-eval", str(post_short),
        "--out", str(tmp_path / "run_short"),
        "--device", "cpu",
    ])
    assert rc_short == 44
    assert dpo_harness == []

    # 2. Half-supplied --baseline-eval or --post-eval rejected by CLI
    with pytest.raises(SystemExit) as exc_base:
        t.main([
            "--model", "fake/gemma-4-12b-it",
            "--dataset-31", str(dataset),
            "--baseline-eval", str(base_full),
            "--out", str(tmp_path / "run_half_base"),
        ])
    assert exc_base.value.code == 2
    with pytest.raises(SystemExit) as exc_post:
        t.main([
            "--model", "fake/gemma-4-12b-it",
            "--dataset-31", str(dataset),
            "--post-eval", str(post_short),
            "--out", str(tmp_path / "run_half_post"),
        ])
    assert exc_post.value.code == 2

    # 3. Incomplete JSON bundle (declared total_tasks > rows, complete=false, status=incomplete)
    rows_2 = [{"task_id": f"v5-hld-{i:03d}", "passed": True} for i in range(2)]
    good_json = tmp_path / "good.json"
    good_json.write_text(json.dumps({"total_tasks": 2, "results": rows_2}), encoding="utf-8")

    trunc_json = tmp_path / "trunc.json"
    trunc_json.write_text(json.dumps({"total_tasks": 5, "results": rows_2}), encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete eval bundle"):
        t.compute_paired_pass_at_1(good_json, trunc_json)

    incomplete_flag = tmp_path / "incomplete_flag.json"
    incomplete_flag.write_text(json.dumps({"complete": False, "results": rows_2}), encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete eval bundle"):
        t.compute_paired_pass_at_1(good_json, incomplete_flag)

    partial_status = tmp_path / "partial.json"
    partial_status.write_text(json.dumps({"status": "partial", "results": rows_2}), encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete eval bundle"):
        t.compute_paired_pass_at_1(good_json, partial_status)

    # 4. Incomplete per-task row (status=pending or complete=false)
    pending_row = _write_jsonl(
        tmp_path / "pending_row.jsonl",
        [
            {"task_id": "v5-hld-000", "passed": True},
            {"task_id": "v5-hld-001", "passed": False, "status": "pending"},
        ],
    )
    with pytest.raises(ValueError, match="incomplete evaluation row"):
        t.compute_paired_pass_at_1(good_json, pending_row)

    # 5. Case-insensitive duplicate task_id and conflicting id/eval_id
    dup_case = _write_jsonl(
        tmp_path / "dup_case.jsonl",
        [
            {"task_id": "v5-hld-000", "passed": True},
            {"task_id": "V5-HLD-000", "passed": False},
        ],
    )
    with pytest.raises(ValueError, match="duplicate task_id"):
        t.compute_paired_pass_at_1(good_json, dup_case)

    conflict_ids = _write_jsonl(
        tmp_path / "conflict_ids.jsonl",
        [{"task_id": "v5-hld-000", "eval_id": "v5-hld-999", "passed": True}],
    )
    with pytest.raises(ValueError, match="conflicting task identifier"):
        t.compute_paired_pass_at_1(good_json, conflict_ids)

    # 6. Case-variant train/eval overlap is rejected
    b_ov = _write_jsonl(tmp_path / "ov_case_b.jsonl", [{"task_id": "OA-PUB-001", "passed": False}])
    p_ov = _write_jsonl(tmp_path / "ov_case_p.jsonl", [{"task_id": "OA-PUB-001", "passed": True}])
    with pytest.raises(ValueError, match="overlap"):
        t.compute_paired_pass_at_1(b_ov, p_ov, train_task_ids={"oa-pub-001"})


def test_compute_paired_pass_at_1_requires_identical_case_and_bundle_metadata(tmp_path):
    # Reused task_id with different case workload metadata must be rejected
    base_meta = _write_jsonl(
        tmp_path / "base_meta.jsonl",
        [{"task_id": "v5-hld-001", "family": "gemm", "variant": 0, "regime": "small", "passed": False}],
    )
    post_diff_family = _write_jsonl(
        tmp_path / "post_diff_family.jsonl",
        [{"task_id": "v5-hld-001", "family": "softmax", "variant": 0, "regime": "small", "passed": True}],
    )
    with pytest.raises(ValueError, match="case metadata differ"):
        t.compute_paired_pass_at_1(base_meta, post_diff_family)

    # Matching case metadata succeeds cleanly
    post_same_meta = _write_jsonl(
        tmp_path / "post_same_meta.jsonl",
        [{"task_id": "v5-hld-001", "family": "gemm", "variant": 0, "regime": "small", "passed": True}],
    )
    ok = t.compute_paired_pass_at_1(base_meta, post_same_meta)
    assert ok["pass_at_1_delta"] == pytest.approx(1.0)

    # Mismatched bundle-level benchmark/split metadata must be rejected
    b_bundle = tmp_path / "b_bundle.json"
    p_bundle = tmp_path / "p_bundle.json"
    b_bundle.write_text(
        json.dumps({
            "benchmark": "optbench_v5h",
            "split": "heldout",
            "results": [{"task_id": "v5-hld-001", "passed": False}],
        }),
        encoding="utf-8",
    )
    p_bundle.write_text(
        json.dumps({
            "benchmark": "optbench_apple",
            "split": "heldout",
            "results": [{"task_id": "v5-hld-001", "passed": True}],
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="bundle 'benchmark' differ"):
        t.compute_paired_pass_at_1(b_bundle, p_bundle)


def test_build_pass_at_1_delta_receipt_rejects_mismatched_pre_post_pairs():
    def _eval_block(pair_ids: list[str], *, task_prefix: str = "oa-pub") -> dict:
        rows = [
            {
                "pair_index": idx,
                "pair_id": pid,
                "task_id": f"{task_prefix}-{idx + 1:03d}",
                "logp_chosen": -1.0,
                "logp_rejected": -2.0,
                "raw_margin": 1.0,
                "dpo_logratio_margin": 0.5,
                "prefers_chosen": True,
            }
            for idx, pid in enumerate(pair_ids)
        ]
        return {
            "pairs_evaluated": len(rows),
            "preference_pass_at_1": 1.0,
            "mean_raw_margin": 1.0,
            "mean_dpo_logratio_margin": 0.5,
            "per_pair": rows,
        }

    ds_info = {
        "path": "dpo31.jsonl",
        "sha256": "a" * 64,
        "pair_count": 31,
        "coverage": {"unique_tasks": 31, "unique_families": 31, "pass_at_1_gap_pairs": 31},
    }
    history = [{"epoch": 0, "loss": 0.69, "acc": 0.5, "margin": 0.0}]
    pre = _eval_block([f"pair-{i:02d}" for i in range(31)])
    post_incomplete = _eval_block([f"pair-{i:02d}" for i in range(30)])
    with pytest.raises(ValueError, match="pair sets differ"):
        t.build_pass_at_1_delta_receipt(
            dataset_info=ds_info,
            encoded_count=31,
            training_cfg={"objective": "dpo"},
            history=history,
            pre_eval=pre,
            post_eval=post_incomplete,
        )

    post_diff_task = _eval_block([f"pair-{i:02d}" for i in range(31)], task_prefix="v5-pub")
    with pytest.raises(ValueError, match="task_id differ"):
        t.build_pass_at_1_delta_receipt(
            dataset_info=ds_info,
            encoded_count=31,
            training_cfg={"objective": "dpo"},
            history=history,
            pre_eval=pre,
            post_eval=post_diff_task,
        )


def test_load_contrastive_dpo_31_rejects_bundle_level_heldout_split_and_benchmark(tmp_path):
    rows = _make_31_pairs()
    bad_split = tmp_path / "bundle_heldout.json"
    bad_split.write_text(
        json.dumps({"split": "heldout", "pair_count": 31, "pairs": rows}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="split"):
        t.load_contrastive_dpo_31(bad_split)

    bad_bench = tmp_path / "bundle_bench.json"
    bad_bench.write_text(
        json.dumps({"benchmarks": ["optbench-v5h"], "pair_count": 31, "pairs": rows}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="benchmark"):
        t.load_contrastive_dpo_31(bad_bench)
