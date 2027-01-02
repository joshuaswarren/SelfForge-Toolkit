"""The Gen-8.3 35B-A3B Forge job: run config, loss mask, LoRA scope and dispatch policy.

``scripts/gen83_35b_a3b_forge_train.py`` is uploaded alone to a Forge worker, so it
cannot import this repository; these tests pin the pieces that must agree with it:

- the run config against ``configs/five-domain.json`` (the SelfForge-35B recipe and
  its colab-a100 profile) and the committed corpus bytes,
- the assistant-tail loss mask and the empty ``<think></think>`` scaffold handling
  against a stub tokenizer shaped like the pinned Qwen4 template,
- the full-attention LoRA scope against ``scripts/lora_target_scope.py``,
- the free-only dispatch policy and the receipt merge.
"""
import hashlib
import json
import os
import re
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import gen83_35b_a3b_forge_train as job  # noqa: E402
from scripts import lora_target_scope  # noqa: E402
from tools import gen83_forge_dispatch as dispatch  # noqa: E402
from tools import gen83_forge_receipt_merge as merge  # noqa: E402

CONFIG = json.loads((ROOT / "configs" / "gen83-35b-a3b-run.json").read_text())
FIVE_DOMAIN = json.loads((ROOT / "configs" / "five-domain.json").read_text())
CORPUS = ROOT / CONFIG["dataset"]["path"]
SHA256 = re.compile(r"^[0-9a-f]{64}$")
HF_REVISION = re.compile(r"^[0-9a-f]{40}$")  # a HF revision is a git commit


# ---- run config ------------------------------------------------------------------------------

def test_run_config_pins_the_five_domain_recipe():
    recipe = FIVE_DOMAIN["models"]["SelfForge-35B"]
    profile = FIVE_DOMAIN["profiles"]["colab-a100"]
    base, training, placement = CONFIG["base_model"], CONFIG["training"], CONFIG["placement"]
    assert (CONFIG["family"], CONFIG["generation"], CONFIG["schema"]) == ("35B-A3B", "8.3", "selfforge-gen83-run-config/1")
    assert CONFIG["goal"] == "G54"
    assert base["repo"] == recipe["model"] and base["model_type"] == recipe["model_type"]
    assert HF_REVISION.fullmatch(base["revision"]), "the base must be pinned to an exact HF commit"
    assert base["license"] == "apache-2.0" and base["quant"] == "nf4-double"
    assert training["lr"] == recipe["lr"] and training["lora_dropout"] == recipe["lora_dropout"]
    assert training["seq_len"] == profile["seq_len"] and placement["min_gpu_gib"] == profile["min_gib"]
    assert (training["lora_r"], training["lora_alpha"]) == (64, 128), "the Forge LoRA defaults"
    assert training["train_on"] == "assistant_tokens_only" and "not merged" in training["checkpoint"]
    # 10,000,000 x 2048 bf16 is the pinned checkpoint's hashed n-gram table.
    assert placement["min_ram_gib"] > 38.15 and placement["disk_headroom_gib"] > 0
    assert int(base["snapshot_bytes"]) > 100 * 2**30


def test_dataset_block_matches_the_committed_corpus():
    data = CONFIG["dataset"]
    raw = CORPUS.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == data["sha256"]
    rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    assert data["rows"] == len(rows) == 729
    assert data["train_rows"] == sum(r["split"] == "train" for r in rows) == 649
    assert data["val_rows"] == sum(r["split"] == "val" for r in rows) == 80
    assert data["heldout_suites_used"] == [], "the held-out suites must never be trained on"
    assert all(r["messages"][-1]["role"] == "assistant" for r in rows)


def test_dispatch_block_is_free_only_and_under_contract():
    d = CONFIG["forge_dispatch"]
    assert d["tier_policy"] == "free_only" and d["allow_paid"] is False and d["budget_usd"] == "0"
    assert d["queue_provider"] == "colab" and d["gpu"] == "A100" and d["allow_cloud"] is True
    assert "checkpoints/run_receipt.json" in d["expected_artifacts"]
    assert "checkpoints/adapter/adapter_model.safetensors" in d["expected_artifacts"]
    assert isinstance(d["min_steps"], int) and d["min_steps"] >= 1
    assert d["timeout_s"] > 0 and float(d["budget_units"]) > 0
    assert d["script"] == dispatch.FAMILIES["35B-A3B"]["script"] and (ROOT / d["script"]).is_file()
    assert "--family 35B-A3B" in d["driver"]
    fallback = d["promo_credit_fallback"]
    assert fallback["provider"] == "cloudrift" and fallback["gpu"] and fallback["ssh_key"] and fallback["recipe"]
    # The Forge's own price check: cents/h x timeout <= reserved cents x 3600, at the variant's 199 cents/h.
    assert 199 * int(d["timeout_s"]) <= float(fallback["usd"]) * 100 * 3600, "the slice must cover a whole-timeout rental"
    assert FIVE_DOMAIN["profiles"]["cloudrift-96gb"]["min_gib"] <= 96, "the variant is the repo's cloudrift-96gb class"
    budgeted = d["budgeted_fallback"]
    assert budgeted["gpu"] == fallback["gpu"] and budgeted["tier_policy"] == "urgent"
    assert "promotional balance" in budgeted["covered_by"] and "included_credit" in CONFIG["acceptance"]["cost_coverage"]
    assert "metered_spend_usd" not in CONFIG["acceptance"], "the worker never asserts its own spend"


def test_budgeted_fallback_dispatches_automatically_within_the_budget():
    block = CONFIG["forge_dispatch"]
    provider, kwargs = dispatch.budgeted_fallback(block)
    budgeted = block["budgeted_fallback"]
    assert provider == "auto" and kwargs["gpu"] == budgeted["gpu"]
    assert kwargs["allow_paid"] is True and kwargs["budget_usd"] == budgeted["budget_usd"]
    assert kwargs["tier_policy"] == "urgent", "no free-wait head start; the free tiers are still offered first on every tick"
    assert kwargs["timeout"] == int(block["timeout_s"]) and kwargs["expected_artifacts"] and kwargs["min_steps"] == 1
    assert "budget_units" not in kwargs, "the unit budget is a Colab-tier setting"


@pytest.mark.parametrize("breaks, reason", [
    ({"budget_usd": "5.00"}, "does not cover a whole-timeout rental"),
    ({"tier_policy": "free_only"}, "finite free wait"),
    ({"price_usd_per_hour": ""}, "no complete budgeted_fallback"),
])
def test_budgeted_fallback_refuses_an_uncovered_or_unfree_configuration(breaks, reason):
    block = json.loads(json.dumps(CONFIG["forge_dispatch"]))
    block["budgeted_fallback"].update(breaks)
    with pytest.raises(SystemExit, match=reason):
        dispatch.budgeted_fallback(block)


def test_add_with_allow_paid_queues_the_budgeted_fallback(monkeypatch):
    calls = []

    class FakeQueue:
        @staticmethod
        def add(provider, script, **kwargs):
            calls.append((provider, kwargs))
            return {"id": "dh-" + "0" * 32, "state": "queued"}

    monkeypatch.setattr(dispatch, "queue", FakeQueue)
    dispatch.add("35B-A3B", allow_paid=True)
    provider, kwargs = calls[0]
    assert provider == "auto" and kwargs["allow_paid"] is True and kwargs["promo_credits"] == ()
    assert kwargs["budget_usd"] == CONFIG["forge_dispatch"]["budgeted_fallback"]["budget_usd"]
    assert kwargs["goal"] == "G54" and kwargs["expected_artifacts"] and kwargs["min_steps"] == 1


def test_promo_slice_dispatches_automatically_with_the_config_declared_credit(monkeypatch):
    block = CONFIG["forge_dispatch"]
    expires = (datetime.now(UTC) + timedelta(hours=6)).isoformat()
    provider, credits, kwargs = dispatch.promo_slice(block, expires)
    fallback = block["promo_credit_fallback"]
    assert provider == "auto" and credits == ((fallback["gpu"], fallback["usd"], expires),)
    assert "budget_units" not in kwargs and "gpu" not in kwargs, "the Forge refuses both on automatic dispatch"
    assert kwargs["tier_policy"] == "free_only" and kwargs["allow_paid"] is False and kwargs["budget_usd"] == "0"
    assert kwargs["expected_artifacts"] and kwargs["min_steps"] == 1
    assert "CLOUDRIFT_SSH_KEY" not in os.environ, "enqueueing never touches the provider environment"


def test_worker_environment_carries_the_provider_settings_for_every_verb(monkeypatch):
    monkeypatch.delenv("CLOUDRIFT_SSH_KEY", raising=False)
    monkeypatch.delenv("CLOUDRIFT_RECIPE", raising=False)
    dispatch.apply_provider_env("35B-A3B")
    fallback = CONFIG["forge_dispatch"]["promo_credit_fallback"]
    assert os.environ["CLOUDRIFT_SSH_KEY"] == fallback["ssh_key"]
    assert os.environ["CLOUDRIFT_RECIPE"] == fallback["recipe"]
    monkeypatch.setenv("CLOUDRIFT_RECIPE", "operator-recipe")
    dispatch.apply_provider_env("35B-A3B")
    assert os.environ["CLOUDRIFT_RECIPE"] == "operator-recipe", "an operator's environment wins"


@pytest.mark.parametrize("expires, reason", [
    ("", "must be ISO 8601"),
    ("2027-01-01T12:00:00", "timezone"),
    ("not-a-date", "must be ISO 8601"),
])
def test_promo_slice_refuses_a_naive_or_unreadable_expiry(expires, reason):
    with pytest.raises(SystemExit, match=reason):
        dispatch.promo_slice(CONFIG["forge_dispatch"], expires)


def test_promo_slice_refuses_an_expiry_inside_the_job_window():
    block = CONFIG["forge_dispatch"]
    inside = (datetime.now(UTC) + timedelta(seconds=int(block["timeout_s"]) - 60)).isoformat()
    with pytest.raises(SystemExit, match="cover the whole job timeout"):
        dispatch.promo_slice(block, inside)


def test_promo_slice_refuses_a_config_without_a_declared_fallback():
    without = {"timeout_s": 60, **{k: v for k, v in CONFIG["forge_dispatch"].items() if k != "promo_credit_fallback"}}
    with pytest.raises(SystemExit, match="no promo_credit_fallback"):
        dispatch.promo_slice(without, (datetime.now(UTC) + timedelta(days=1)).isoformat())


def test_trainer_reads_the_pinned_config_and_corpus_from_its_own_branch():
    assert job.CONFIG_PATH == "configs/gen83-35b-a3b-run.json"
    assert job.REF == "g54/gen83-35b-a3b-forge-run"
    assert "transformers>=5.27" in " ".join(job.PINNED), "Qwen4MoeForConditionalGeneration ships in 5.27"
    assert "tokenizer-compat/*" in job.SNAPSHOT_PATTERNS
    assert "trust_remote_code=True" not in Path(job.__file__).read_text(), "no remote tokenizer code may run"


# ---- loss mask -------------------------------------------------------------------------------

class StubQwen4:
    """Char-level stub shaped like the pinned Qwen4 chat template (specials split the text)."""

    SPECIAL = {"<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3, "</think>": 4}
    SPLIT = re.compile("(<\\|im_start\\|>|<\\|im_end\\|>|<think>|</think>)")
    SCAFFOLD = True  # the pinned template emits the empty thinking scaffold

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        assert tokenize is False
        text = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
        for message in messages:
            if message["role"] == "user":
                text += "<|im_start|>user\n" + message["content"] + "<|im_end|>\n"
            else:
                scaffold = "<think></think>" if self.SCAFFOLD else ""
                text += "<|im_start|>assistant\n" + scaffold + message["content"].strip() + "<|im_end|>\n"
        if add_generation_prompt:
            text += "<|im_start|>assistant\n<think>"
        return text

    def __call__(self, text, add_special_tokens=False, **_):
        assert add_special_tokens is False
        ids = []
        for part in self.SPLIT.split(text):
            if not part:
                continue
            ids.extend([self.SPECIAL[part]] if part in self.SPECIAL else [100 + ord(c) for c in part])
        return SimpleNamespace(input_ids=ids)


def _row(answer="Paris is the capital.", user="Capital of France?", rid="general/capital-000"):
    return {"id": rid, "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]}


def _encode(row, tok, seq_len=2048):
    return job.encode_row(
        row,
        lambda messages, generate: tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=generate),
        lambda text: tok(text, add_special_tokens=False).input_ids,
        seq_len,
    )


def test_mask_supervises_the_answer_and_im_end_only_after_the_scaffold():
    tok = StubQwen4()
    e = _encode(_row(), tok)
    ids, labels = e["input_ids"], e["labels"]
    assert e["mask_mode"] == "assistant_tail" and e["scaffold_masked"] is True
    assert e["n_train_tokens"] == len("Paris is the capital.") + 1
    boundary = len(ids) - 1 - len("Paris is the capital.")  # the final <|im_end|> id closes the answer
    assert ids[boundary - 2:boundary] == [3, 4], "the empty <think></think> scaffold sits before the boundary"
    assert labels[:boundary] == [-100] * boundary
    assert [x for x in labels[boundary:] if x != -100] == [100 + ord(c) for c in "Paris is the capital."] + [2]
    assert ids[-1] == 2, "the inter-turn newline after <|im_end|> is dropped, not supervised"


def test_mask_trims_the_answer_like_the_template_does():
    e = _encode(_row(answer="  leading and trailing  \n"), StubQwen4())
    assert e["mask_mode"] == "assistant_tail" and e["scaffold_masked"]
    assert e["n_train_tokens"] == len("leading and trailing") + 1


def test_mask_refuses_a_template_drift_that_drops_the_scaffold():
    class Drifted(StubQwen4):
        SCAFFOLD = False

    e = _encode(_row(), Drifted())
    assert e["mask_mode"] == "assistant_tail" and e["scaffold_masked"] is False


def test_mask_refuses_a_row_without_a_final_assistant_turn_or_an_empty_answer():
    with pytest.raises(ValueError, match="assistant turn"):
        _encode({"id": "x", "messages": [{"role": "user", "content": "q"}]}, StubQwen4())
    with pytest.raises(ValueError, match="empty assistant"):
        _encode(_row(answer="   "), StubQwen4())


def test_mask_records_degraded_modes_instead_of_guessing():
    full = [9, 9, 7, 8]
    assert job.tail_boundary(full, [7, 8]) == (2, "assistant_tail")
    assert job.tail_boundary(full, [6, 8]) == (0, "full_text")
    assert job.tail_boundary([9, 7, 8, 5], [7, 8]) == (1, "assistant_span_search")


def test_truncation_keeps_the_answer_and_drops_old_context():
    full = _encode(_row(), StubQwen4())
    short = _encode(_row(), StubQwen4(), seq_len=len(full["input_ids"]) - 10)
    assert short["mask_mode"] == "assistant_tail_truncated"
    assert len(short["input_ids"]) == len(full["input_ids"]) - 10
    assert short["input_ids"][-40:] == full["input_ids"][-40:]
    assert short["n_train_tokens"] == full["n_train_tokens"] and short["scaffold_masked"] is True


def test_direct_reply_prefix_prefills_only_an_immediately_closed_think():
    prompt = "<|im_start|>assistant\n<think>"
    assert job.direct_reply_prefix(prompt, prompt + "</think>answer<|im_end|>\n") == prompt + "</think>"
    assert job.direct_reply_prefix(prompt, prompt + "\n</think>answer") == prompt + "\n</think>"
    assert job.direct_reply_prefix(prompt, prompt + "reasoning</think>answer") == prompt, "a nonempty reasoning block stays trainable"
    assert job.direct_reply_prefix("<|im_start|>assistant\n", "<|im_start|>assistant\nanswer") == "<|im_start|>assistant\n"


# ---- LoRA scope ------------------------------------------------------------------------------

def _module_tree():
    """Named modules shaped like Qwen4MoeForConditionalGeneration at the pinned revision."""
    linear, vector = SimpleNamespace(weight=SimpleNamespace(ndim=2)), SimpleNamespace(weight=SimpleNamespace(ndim=1))
    full = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}
    modules = []
    for i in range(40):
        base = f"model.language_model.layers.{i}"
        modules += [(f"{base}.input_layernorm", vector), (f"{base}.mlp.gate", linear),
                    (f"{base}.mlp.experts.0.gate_up_proj", linear), (f"{base}.mlp.shared_expert.gate_up_proj", linear)]
        if i in full:
            modules += [(f"{base}.self_attn.{p}", linear) for p in ("q_proj", "k_proj", "v_proj", "o_proj")]
            modules += [(f"{base}.self_attn.indexer.wq", linear)]
        else:
            modules += [(f"{base}.linear_attn.in_proj_qkv", linear), (f"{base}.linear_attn.out_proj", linear)]
    modules += [("model.visual.blocks.0.attn.qkv", linear), ("model.visual.blocks.0.attn.proj", linear),
                ("mtp.layers.0.self_attn.q_proj", linear), ("model.language_model.lm_head", linear),
                ("model.language_model.layers.1.ple.ple_embedding.ngram_embedding", vector)]
    kinds = ["full_attention" if i in full else "linear_attention" for i in range(40)]
    return modules, kinds


def test_scope_selects_full_attention_projections_and_nothing_else():
    modules, kinds = _module_tree()
    layers = job.full_attention_layers(kinds, 40)
    assert layers == {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}
    paths = job.select_targets(modules, layers)
    assert len(paths) == 30 and all(re.search(r"\.layers\.(3|7|11|15|19|23|27|31|35|39)\.self_attn\.[qvo]_proj$", p) for p in paths)
    assert not any(any(bad in p for p in paths) for bad in ("k_proj", "visual", "mtp", "indexer", "experts", "linear_attn", "lm_head", "ngram"))
    # The repo's resolver agrees on the same modules for the same schedule minus k_proj.
    repo_paths = [
        p for p in lora_target_scope.projection_paths(SimpleNamespace(named_modules=lambda: iter(modules)), layers)
        if not p.endswith(".k_proj")
    ]
    assert paths == repo_paths


def test_scope_regex_matches_exactly_the_selected_paths_like_the_repo_regex():
    modules, kinds = _module_tree()
    paths = job.select_targets(modules, job.full_attention_layers(kinds, 40))
    regex, repo_regex = job.target_regex(paths), lora_target_scope.target_regex(paths)
    names = [name for name, _ in modules] + ["model.language_model.layers.3.self_attn.q_proj.lora_A"]
    mine = {n for n in names if re.fullmatch(regex, n)}
    theirs = {n for n in names if re.fullmatch(repo_regex, n)}
    assert mine == theirs == set(paths)
    assert not any("k_proj" in n for n in mine)


def test_scope_refuses_an_incomplete_schedule_or_a_layer_without_projections():
    with pytest.raises(ValueError, match="schedule"):
        job.full_attention_layers(["full_attention"] * 39, 40)
    with pytest.raises(ValueError, match="schedule"):
        job.full_attention_layers(None, 40)
    modules, kinds = _module_tree()
    with pytest.raises(ValueError, match="no supported full-attention LoRA projections"):
        job.select_targets(modules[:-1] + [("x", 1)], job.full_attention_layers(kinds, 40) | {40})


def test_expected_trainables_name_both_lora_sides_of_every_path():
    assert job.expected_trainables(["a.q_proj", "a.o_proj"]) == {
        "base_model.model.a.q_proj.lora_A.default.weight", "base_model.model.a.q_proj.lora_B.default.weight",
        "base_model.model.a.o_proj.lora_A.default.weight", "base_model.model.a.o_proj.lora_B.default.weight"}


def test_lr_schedule_warms_up_then_decays_to_a_tenth():
    peak, warmup, total = 2e-5, 8, 82
    assert job.lr_at(0, total, warmup, peak) == pytest.approx(peak / warmup)
    assert job.lr_at(warmup - 1, total, warmup, peak) == pytest.approx(peak)
    after = [job.lr_at(step, total, warmup, peak) for step in range(warmup, total + 1)]
    assert after == sorted(after, reverse=True) and after[-1] == pytest.approx(0.1 * peak)


# ---- dispatch and receipt merge --------------------------------------------------------------

def test_enqueue_kwargs_come_from_the_config_and_paid_policies_are_refused():
    kwargs = dispatch.enqueue_kwargs(CONFIG["forge_dispatch"])
    assert kwargs == {
        "gpu": "A100", "tier_policy": "free_only", "allow_cloud": True, "allow_paid": False,
        "budget_usd": "0", "timeout": int(CONFIG["forge_dispatch"]["timeout_s"]), "budget_units": "40",
        "expected_artifacts": ("checkpoints/run_receipt.json", "checkpoints/adapter/adapter_model.safetensors"),
        "min_steps": 1,
    }
    assert kwargs["timeout"] == 10800, "the 35B-A3B job needs the download, two NF4 loads and training"
    twelve = dispatch.config("12B-Dense")["forge_dispatch"]
    assert "expected_artifacts" not in dispatch.enqueue_kwargs(twelve) and "min_steps" not in dispatch.enqueue_kwargs(twelve)
    for paid in ({"allow_paid": True}, {"budget_usd": "5"}, {"tier_policy": "standard"}):
        with pytest.raises(SystemExit, match="refused"):
            dispatch.enqueue_kwargs({**CONFIG["forge_dispatch"], **paid})


@pytest.mark.parametrize("family", sorted(dispatch.FAMILIES))
def test_add_queues_the_family_script_under_the_config_policy(monkeypatch, family):
    calls = []

    class FakeQueue:
        @staticmethod
        def add(provider, script, **kwargs):
            calls.append((provider, Path(script).relative_to(ROOT).as_posix(), kwargs))
            return {"id": "dh-" + "0" * 32, "state": "queued", **kwargs}

    monkeypatch.setattr(dispatch, "queue", FakeQueue)
    row = dispatch.add(family)
    provider, script, kwargs = calls[0]
    cfg = dispatch.config(family)["forge_dispatch"]
    assert row["state"] == "queued" and provider == cfg["queue_provider"] and script == cfg["script"]
    assert kwargs["tier_policy"] == "free_only" and kwargs["allow_paid"] is False and kwargs["budget_usd"] == "0"
    assert kwargs["timeout"] == int(cfg["timeout_s"])
    if family == "35B-A3B":
        assert calls[0][2]["expected_artifacts"] and calls[0][2]["min_steps"] == 1
    else:
        assert "expected_artifacts" not in kwargs and "min_steps" not in kwargs


def test_add_with_promo_credit_queues_automatic_dispatch(monkeypatch):
    calls = []
    monkeypatch.delenv("CLOUDRIFT_SSH_KEY", raising=False)
    monkeypatch.delenv("CLOUDRIFT_RECIPE", raising=False)

    class FakeQueue:
        @staticmethod
        def add(provider, script, **kwargs):
            calls.append((provider, kwargs))
            return {"id": "dh-" + "0" * 32, "state": "queued"}

    monkeypatch.setattr(dispatch, "queue", FakeQueue)
    expires = (datetime.now(UTC) + timedelta(hours=6)).isoformat()
    dispatch.add("35B-A3B", promo_expires=expires)
    provider, kwargs = calls[0]
    fallback = CONFIG["forge_dispatch"]["promo_credit_fallback"]
    assert provider == "auto" and kwargs["goal"] == "G54"
    assert kwargs["promo_credits"] == ((fallback["gpu"], fallback["usd"], expires),)
    assert "budget_units" not in kwargs and "gpu" not in kwargs and kwargs["allow_paid"] is False


def test_add_refuses_a_config_that_belongs_to_another_family(monkeypatch):
    cfg = json.loads(json.dumps(CONFIG))
    cfg["family"] = "12B-Dense"
    monkeypatch.setattr(dispatch, "config", lambda family: cfg)
    with pytest.raises(SystemExit, match="not the 35B-A3B run config"):
        dispatch.add("35B-A3B")


def _merge(tmp_path, monkeypatch, *, state="succeeded", receipt_id="dh-" + "a" * 32):
    run_dir = tmp_path / "dh-run"
    ckpt = run_dir / "checkpoints"
    (ckpt / "adapter").mkdir(parents=True)
    (ckpt / "adapter" / "adapter_model.safetensors").write_bytes(b"adapter")
    (ckpt / "run_receipt.json").write_text(json.dumps({"forge_job_id": receipt_id, "schema": "selfforge-gen83-35b-a3b-forge-run/1"}))
    queue_file = tmp_path / "compute-queue.json"
    queue_file.write_text(json.dumps({"jobs": [{
        "id": "dh-" + "a" * 32, "state": state, "tier": "subscription_included", "selected_provider": "colab",
        "selected_gpu": "A100", "digest": "d" * 64, "queued_at": "t0", "heartbeat": "t1", "gpu_util": 0,
        "compute_units_used": "1.45", "budget_usd": "0", "allow_paid": False, "tier_policy": "free_only",
    }]}))
    out = tmp_path / "receipt.json"
    argv = ["gen83_forge_receipt_merge.py", "--run-dir", str(run_dir), "--job-id", "dh-" + "a" * 32,
            "--queue", str(queue_file), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    return merge.main(), out


def test_receipt_merge_refuses_a_job_that_did_not_succeed(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="is not 'succeeded'"):
        _merge(tmp_path, monkeypatch, state="failed")


def test_receipt_merge_refuses_a_receipt_from_another_job(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="!= requested"):
        _merge(tmp_path, monkeypatch, receipt_id="dh-" + "b" * 32)


def test_receipt_merge_writes_the_queue_row_cost_fields(tmp_path, monkeypatch):
    code, out = _merge(tmp_path, monkeypatch)
    assert code == 0 and out.is_file()
    receipt = json.loads(out.read_text())
    assert receipt["extracted_from_tar"] is False and receipt["checkpoint_tar_sha256"] is None
    assert receipt["forge_job"]["state"] == "succeeded" and receipt["forge_job"]["tier"] == "subscription_included"
    assert receipt["forge_job"]["cost"] == {
        "compute_units_used": "1.45", "budget_usd": "0", "allow_paid": False, "tier_policy": "free_only"}
    assert "promo_credits" not in receipt["forge_job"]


def test_receipt_merge_attaches_credit_evidence_only_for_the_same_job(tmp_path, monkeypatch):
    code, out = _merge(tmp_path, monkeypatch)
    assert code == 0 and "included_credit" not in json.loads(out.read_text())
    evidence = tmp_path / "credit.json"
    evidence.write_text(json.dumps({"schema": "selfforge-cloudrift-included-credit/1", "forge_job_id": "dh-" + "b" * 32}))
    monkeypatch.setattr(sys, "argv", ["m", "--run-dir", str(tmp_path / "dh-run"), "--job-id", "dh-" + "a" * 32,
                                      "--queue", str(tmp_path / "compute-queue.json"), "--out", str(out),
                                      "--credit-evidence", str(evidence)])
    with pytest.raises(SystemExit, match="credit evidence is for job"):
        merge.main()
    evidence.write_text(json.dumps({"forge_job_id": "dh-" + "a" * 32, "covered_by_included_credit": True}))
    assert merge.main() == 0
    assert json.loads(out.read_text())["included_credit"]["covered_by_included_credit"] is True


def _ledger(with_card: bool) -> list[dict]:
    rows = [
        {"created_at": "2026-12-07T22:37:16Z", "amount": 100000, "info": "PromoCode: promo_code: sample-grant-1000"},
        {"created_at": "2027-01-01T05:00:00Z", "amount": -129,
         # the ledger bills the executor id, not the instance id: the rental's name is the join
         "info": {"Usage": {"resource_id": "executor-1", "resource_type": "Compute", "resource_name": "quiet-otter-1"}}},
        {"created_at": "2027-01-01T05:10:00Z", "amount": -7,
         "info": {"Usage": {"resource_id": "vm-other", "resource_type": "Compute", "resource_name": "loud-otter-2"}}},
    ]
    if with_card:
        rows.append({"created_at": "2026-12-20T00:00:00Z", "amount": 5000, "info": {"CardPayment": {}}})
    return rows


def test_credit_evidence_proves_included_coverage_from_the_ledger():
    from tools import gen83_cloudrift_credit_evidence as evidence  # noqa: PLC0415 - local import keeps the module list short

    instances = [{"id": "vm-job", "instance_name": "quiet-otter-1", "status": "Inactive", "created_at": "t0",
                  "tags": ["dh-" + "a" * 32], "resources_released": True}]
    doc = evidence.summarize("dh-" + "a" * 32, 42200, "2027-01-01T04:25:00Z", {"balance": 42064, "pending": 0, "holds": []},
                             _ledger(False), instances)
    assert doc["job_usage_total_cents"] == -129 and len(doc["job_rentals"]) == 1
    assert doc["observed_delta_cents"] == 136, "the delta also carries another lane's 7 cents"
    assert doc["ledger"]["card_payment_entries"] == 0 and doc["ledger"]["usage_total_cents"] == -136
    assert doc["covered_by_included_credit"] is True
    tainted = evidence.summarize("dh-" + "a" * 32, 42200, "t", {"balance": 42064}, _ledger(True), instances)
    assert tainted["ledger"]["card_payment_entries"] == 1 and tainted["covered_by_included_credit"] is False
    assert evidence.entry_kind("PromoCode: promo_code: x") == "PromoCode" and evidence.entry_kind({"Usage": {}}) == "Usage"
    assert evidence.entry_kind(None) == "unknown"


def test_receipt_merge_keeps_the_cloudrift_promo_cost_fields(tmp_path, monkeypatch):
    run_dir = tmp_path / "dh-run"
    (run_dir / "checkpoints" / "adapter").mkdir(parents=True)
    (run_dir / "checkpoints" / "run_receipt.json").write_text(json.dumps({"forge_job_id": "dh-" + "c" * 32}))
    credit = {"gpu": "l40s-24c-kn.1", "usd": "5.00", "expires": "2027-01-01T12:00:00+00:00"}
    queue_file = tmp_path / "compute-queue.json"
    queue_file.write_text(json.dumps({"jobs": [{
        "id": "dh-" + "c" * 32, "state": "succeeded", "tier": "expiring_promo_credit", "selected_provider": "cloudrift",
        "selected_gpu": "l40s-24c-kn.1", "digest": "d" * 64, "queued_at": "t0", "heartbeat": "t1", "gpu_util": 97,
        "budget_usd": "0", "allow_paid": False, "tier_policy": "free_only", "promo_usd": "5.00",
        "promo_expires": credit["expires"], "promo_credits": [credit],
        "elapsed_seconds": 4212.3, "usd_per_hour": "0.65", "estimated_cost_usd": "0.760554",
    }]}))
    out = tmp_path / "receipt.json"
    monkeypatch.setattr(sys, "argv", ["m", "--run-dir", str(run_dir), "--job-id", "dh-" + "c" * 32,
                                      "--queue", str(queue_file), "--out", str(out)])
    assert merge.main() == 0
    job = json.loads(out.read_text())["forge_job"]
    assert job["tier"] == "expiring_promo_credit" and job["selected_provider"] == "cloudrift"
    assert job["promo_credits"] == [credit]
    assert job["cost"] == {
        "budget_usd": "0", "allow_paid": False, "tier_policy": "free_only", "promo_usd": "5.00",
        "promo_expires": credit["expires"], "elapsed_seconds": 4212.3, "usd_per_hour": "0.65",
        "estimated_cost_usd": "0.760554"}
    assert "compute_units_used" not in job["cost"]
