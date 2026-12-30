"""Distillation data exporter: verified 594B teacher rollouts -> SFT JSONL.

Covers the fail-closed verification gate, the G21 oracle gate (no rollout is
exported without a passing kernel, inference, RSI and Remnic score bound to
its bytes), the two pinned token formats (``gemma4_unified`` for
SelfForge-12B, Qwen4 ChatML for SelfForge-35B), answer-only completion
isolation, refuse paths and CLI exit codes. CPU-only and deterministic; no
GPU, network service or teacher checkpoint.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from selfforge.distill_export import (
    GEMMA_EMPTY_THOUGHT,
    ORACLES,
    ORACLE_SCHEMA,
    REFUSE,
    SCHEMA,
    export_batch,
    load_batch,
    load_oracle_scores,
    main,
    render_gemma4,
    render_qwen4,
)
from selfforge.teacher_rollout_verifier import (
    INKLING_2_SMALL_594B_MODEL,
    SCHEMA as TRACE_SCHEMA,
    TEACHER_PARAMETER_COUNT,
    seal_teacher_rollout,
    verify_teacher_rollout,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

SAMPLE = ROOT / "data" / "distill_export_sample"
PROMPT = [
    {"role": "user", "content": "Why does MoE routing need capacity factors?"},
]
RESPONSE = "Without it, hot experts saturate their capacity and drop tokens."
BUNDLE_SHA256 = hashlib.sha256(b"remnic bundle").hexdigest()


def valid_trace(trace_id: str = "teacher-0001", *, target: str = "cuda",
                messages: list | None = None, response: str = RESPONSE,
                reasoning: str | None = None) -> dict:
    """A sealed unit trace with a renderable SFT payload."""
    unsigned = {
        "schema": TRACE_SCHEMA,
        "trace_id": trace_id,
        "teacher": {"model": INKLING_2_SMALL_594B_MODEL, "parameter_count": TEACHER_PARAMETER_COUNT},
        "target": {"backend": target, "arch": "sm_89" if target == "cuda" else "apple-m4-max"},
        "vocab_size": 262_144,
        "tokens": [1523, 88291, 17],
        "logits": [
            {"indices": [400, 1523, 100000], "values": [1.25, 8.5, -2.0]},
            {"indices": [12, 88, 88291], "values": [-0.5, 2.25, 9.125]},
            {"indices": [17, 300, 5000], "values": [10.0, 0.125, -4.75]},
        ],
        "messages": PROMPT if messages is None else messages,
        "response": response,
    }
    if reasoning is not None:
        unsigned["reasoning"] = reasoning
    return seal_teacher_rollout(unsigned)


def write_batch(path: Path, traces: list[dict]) -> Path:
    path.write_text("".join(json.dumps(t) + "\n" for t in traces), encoding="utf-8")
    return path


def scores(trace: dict, **overrides) -> dict:
    """A ledger row holding four passing oracle scores for one sealed trace,
    shaped as the local oracles emit them; ``kernel=``/``rsi=``/... replace one.
    A measured kernel pass comes from the rollout's own accelerator."""
    report = verify_teacher_rollout(trace)
    assert report.accepted, "scores are only ever written for a verified rollout"
    return {
        "schema": ORACLE_SCHEMA, "trace_id": trace["trace_id"], "trace_sha256": trace["trace_sha256"],
        "oracles": {
            "kernel": {"verdict": "pass", "verifier": report.target,
                       "task_id": "v5-pub-001" if report.target == "cuda" else "oa-pub-001",
                       "speedup": 2.5, "max_abs_err": 0.0},
            "inference": {"verdict": "pass", "target": report.target, "token_count": report.token_count,
                          "logit_rows": report.logit_rows, "vocab_size": report.vocab_size},
            "rsi": {"verdict": "pass", "finish_reason": "stop"},
            "remnic": {"verdict": "pass", "records": 3, "bundle_sha256": BUNDLE_SHA256},
            **overrides,
        },
    }


def export_cli(batch: Path, ledger: Path, out_dir: Path, *extra: str,
               model: str = "both") -> tuple[int, dict]:
    """Run the scripts/ wrapper; return its exit code and the receipt it printed."""
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "distill_export.py"), str(batch),
         "--model", model, "--oracle-scores", str(ledger), "--out-dir", str(out_dir), "--json", *extra],
        capture_output=True, text=True, timeout=90)
    return proc.returncode, json.loads(proc.stdout)


# ---------------------------------------------------------------------------
# Token formats
# ---------------------------------------------------------------------------

def test_gemma4_render_pins_the_unified_turn_format():
    messages = PROMPT + [{"role": "assistant", "content": RESPONSE}]
    assert render_gemma4(messages) == (
        "<bos><|turn>user\nWhy does MoE routing need capacity factors?<turn|>\n"
        f"<|turn>model\n{RESPONSE}<turn|>\n"
    )
    assert render_gemma4(PROMPT, add_generation_prompt=True) == (
        "<bos><|turn>user\nWhy does MoE routing need capacity factors?<turn|>\n"
        f"<|turn>model\n{GEMMA_EMPTY_THOUGHT}"
    )


def test_gemma4_empty_thought_constant_matches_train_qlora():
    import train_qlora  # noqa: E402  (scripts/ on sys.path)

    assert GEMMA_EMPTY_THOUGHT == train_qlora._GEMMA_EMPTY_THOUGHT


@pytest.mark.parametrize("messages,generation_prompt,expected_suffix", [
    (PROMPT, True, "<|im_start|>assistant\n<think>\n"),
    (PROMPT + [{"role": "assistant", "content": RESPONSE}], False,
     f"<think>\n</think>\n\n{RESPONSE}<|im_end|>\n"),
])
def test_qwen4_render_pins_chatml(messages, generation_prompt, expected_suffix):
    rendered = render_qwen4(messages, add_generation_prompt=generation_prompt)
    assert rendered.endswith(expected_suffix)
    assert rendered.startswith("<|im_start|>user\nWhy does MoE routing need capacity factors?<|im_end|>\n")


def test_qwen4_renderer_matches_gen8_hygiene():
    """Byte-parity with scripts/gen8_data_template_hygiene.render_qwen35."""
    import gen8_data_template_hygiene as hygiene  # noqa: E402  (scripts/ on sys.path)

    conversations = [
        PROMPT,
        PROMPT + [{"role": "assistant", "content": RESPONSE, "reasoning_content": "step"}],
        [{"role": "system", "content": "be terse"}, *PROMPT,
         {"role": "assistant", "content": "a"},
         {"role": "user", "content": "again"},
         {"role": "assistant", "content": "b"}],
        PROMPT + [{"role": "assistant", "content": "x", "thinking": "y"}],
    ]
    for messages in conversations:
        for generation_prompt in (False, True):
            assert render_qwen4(messages, add_generation_prompt=generation_prompt) == \
                hygiene.render_qwen35(messages, add_generation_prompt=generation_prompt)


# ---------------------------------------------------------------------------
# Export gate
# ---------------------------------------------------------------------------

def test_export_produces_answer_only_rows_for_both_families():
    trace = valid_trace()
    receipt = export_batch([trace], ["SelfForge-12B", "SelfForge-35B"], oracle_scores=[scores(trace)])
    assert receipt["ok"] and receipt["batch"] == {
        "traces": 1, "verified": 1, "rejected_verifier": 0, "rejection_codes": {}}
    twelve, thirty_five = (receipt["families"][f]["rows"][0] for f in
                           ("SelfForge-12B", "SelfForge-35B"))
    assert twelve["model"] == "google/gemma-4-12B-it"
    assert thirty_five["model"] == "Qwen/Qwen4-35B-A3B"
    for row in (twelve, thirty_five):
        assert row["text"].startswith(row["prompt"])
        assert row["completion"] == row["text"][len(row["prompt"]):]
        assert row["completion"] and RESPONSE in row["completion"]
        # Every exported row carries the verdicts that let it through the gate.
        assert row["oracles"] == {name: "pass" for name in ORACLES}
    # The Gemma empty-thought block stays masked out of the supervised span.
    assert GEMMA_EMPTY_THOUGHT not in twelve["completion"]
    assert twelve["completion"].endswith(f"{RESPONSE}<turn|>\n")
    # The Qwen completion closes the think block the generation prompt opened
    # and ends at im_end.
    assert thirty_five["completion"].startswith(f"</think>\n\n{RESPONSE}<|im_end|>\n")


@pytest.mark.parametrize("response", [RESPONSE, GEMMA_EMPTY_THOUGHT + RESPONSE])
def test_gemma_export_matches_answer_only_inputs_and_labels(response):
    import train_qlora
    from test_answer_only_training import Gemma4Tokenizer

    trace = valid_trace(response=response)
    receipt = export_batch([trace], ["SelfForge-12B"], oracle_scores=[scores(trace)])
    [row] = receipt["families"]["SelfForge-12B"]["rows"]
    messages = [*trace["messages"], {"role": "assistant", "content": response}]
    tokenizer = Gemma4Tokenizer()
    [training] = train_qlora.answer_only([{"messages": messages}], tokenizer, seq_len=1024)

    assert row["prompt"] == tokenizer.apply_chat_template(
        trace["messages"], tokenize=False, add_generation_prompt=True)
    assert row["completion"] == f"{RESPONSE}<turn|>\n"
    assert list(row["text"].encode()) == training["input_ids"]
    assert [-100] * len(row["prompt"].encode()) + list(row["completion"].encode()) == training["labels"]


def test_qwen_reasoning_lands_in_the_completion():
    trace = valid_trace(reasoning="capacity first")
    receipt = export_batch([trace], ["SelfForge-35B"], oracle_scores=[scores(trace)])
    [row] = receipt["families"]["SelfForge-35B"]["rows"]
    assert row["completion"].startswith(f"capacity first</think>\n\n{RESPONSE}<|im_end|>\n")


def test_rejected_and_resealed_malformed_traces_are_skipped_and_counted():
    corrupted = valid_trace("teacher-corrupt")
    corrupted["logits"][0]["values"][1] = -8.5  # receipt no longer matches
    resealed_bad = valid_trace("teacher-semantic")
    resealed_bad["logits"][1]["indices"] = [12, 88, 88290]  # sampled id missing
    resealed_bad = seal_teacher_rollout(resealed_bad)
    ok = valid_trace("teacher-ok")
    receipt = export_batch([corrupted, resealed_bad, ok], ["SelfForge-12B"], oracle_scores=[scores(ok)])
    assert receipt["batch"]["verified"] == 1
    assert receipt["batch"]["rejected_verifier"] == 2
    # The unresealed corruption fails both receipts; the resealed semantic
    # break fails only validation.
    assert set(receipt["batch"]["rejection_codes"]) == {
        "logits_sha256_mismatch", "trace_sha256_mismatch", "sampled_token_missing"}
    assert len(receipt["families"]["SelfForge-12B"]["rows"]) == 1


def test_system_prompt_is_unrenderable_for_gemma_but_exported_for_qwen():
    plain = valid_trace("teacher-plain")
    with_system = valid_trace(
        "teacher-system", messages=[{"role": "system", "content": "be terse"}, *PROMPT])
    receipt = export_batch([plain, with_system], ["SelfForge-12B", "SelfForge-35B"],
                           oracle_scores=[scores(plain), scores(with_system)])
    assert receipt["ok"]
    assert receipt["unrenderable"] == {"SelfForge-12B": {"gemma4_unsupported_role": 1}}
    assert len(receipt["families"]["SelfForge-12B"]["rows"]) == 1
    assert len(receipt["families"]["SelfForge-35B"]["rows"]) == 2


@pytest.mark.parametrize("mutation", [
    lambda t: t.pop("response"),
    lambda t: t.update(response="   "),
    lambda t: t.update(messages=[]),
    lambda t: t.update(messages=[{"role": "user"}]),
])
def test_verified_trace_without_usable_payload_refuses(mutation, tmp_path):
    # Re-seal so the verifier still accepts the trace and the payload gate is
    # what refuses the run.
    trace = valid_trace()
    mutation(trace)
    trace = seal_teacher_rollout(trace)
    receipt_path = tmp_path / "receipt.json"
    batch = write_batch(tmp_path / "batch.jsonl", [trace])
    ledger = write_batch(tmp_path / "oracle-scores.jsonl", [scores(trace)])
    assert main([str(batch), "--model", "SelfForge-12B", "--oracle-scores", str(ledger),
                 "--receipt", str(receipt_path)]) == REFUSE
    refusal = json.loads(receipt_path.read_text())
    assert refusal["schema"] == SCHEMA and refusal["ok"] is False and refusal["refuse"] == REFUSE


def test_duplicate_trace_id_refuses(tmp_path):
    trace = valid_trace()
    batch = write_batch(tmp_path / "batch.jsonl", [trace, trace])
    with pytest.raises(ValueError, match="duplicate trace_id"):
        export_batch(load_batch(batch), ["SelfForge-12B"], oracle_scores=[scores(trace)])


def test_batch_without_any_verified_trace_refuses(tmp_path):
    trace = valid_trace()
    trace["tokens"] = [7]
    trace["logits"] = [{"indices": [400, 1523], "values": [1.25, 8.5]}]
    batch = write_batch(tmp_path / "batch.jsonl", [seal_teacher_rollout(trace)])
    with pytest.raises(ValueError, match="no verified rollout traces"):
        export_batch(load_batch(batch), ["SelfForge-12B"], oracle_scores=[])


def test_duplicate_json_key_refuses(tmp_path):
    path = tmp_path / "batch.jsonl"
    path.write_text('{"schema": "x", "schema": "y"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_batch(path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_writes_sft_jsonl_and_receipt_for_both_models(tmp_path):
    traces = [valid_trace("teacher-a"),
              valid_trace("teacher-b", target="metal", reasoning="hot experts first")]
    batch = write_batch(tmp_path / "batch.jsonl", traces)
    out_dir = tmp_path / "out"
    receipt_path = tmp_path / "receipt.json"
    ledger = write_batch(tmp_path / "oracle-scores.jsonl", [scores(t) for t in traces])
    code = main([str(batch), "--model", "both", "--oracle-scores", str(ledger),
                 "--out-dir", str(out_dir), "--receipt", str(receipt_path)])
    assert code == 0
    receipt = json.loads(receipt_path.read_text())
    assert receipt["schema"] == SCHEMA and receipt["ok"]
    assert receipt["answer_only"] is True
    for family, slug in (("SelfForge-12B", "12b"), ("SelfForge-35B", "35b")):
        entry = receipt["families"][family]
        assert entry["rows"] == 2
        data = (out_dir / f"distill-sft-{slug}.jsonl").read_text(encoding="utf-8")
        assert len(data.splitlines()) == 2
        for line in data.splitlines():
            row = json.loads(line)
            assert row["family"] == family and row["completion"]
            assert row["oracles"] == {name: "pass" for name in ORACLES}
        assert entry["sha256"]
    twelve = [json.loads(line) for line in
              (out_dir / "distill-sft-12b.jsonl").read_text(encoding="utf-8").splitlines()]
    assert twelve[1]["trace_sha256"] != twelve[0]["trace_sha256"]


def test_cli_export_is_deterministic(tmp_path):
    traces = [valid_trace(f"teacher-{n}") for n in range(3)]
    digests = set()
    for run in range(2):
        out_dir = tmp_path / f"run{run}"
        ledger = write_batch(tmp_path / f"oracle-scores{run}.jsonl", [scores(t) for t in traces])
        code = main([str(write_batch(tmp_path / f"batch{run}.jsonl", traces)),
                     "--model", "both", "--oracle-scores", str(ledger), "--out-dir", str(out_dir)])
        assert code == 0
        for slug in ("12b", "35b"):
            digests.add((slug, (out_dir / f"distill-sft-{slug}.jsonl").read_bytes()))
    assert len(digests) == 2  # one distinct payload per family


def test_scripts_wrapper_exits_44_on_an_unusable_batch(tmp_path):
    trace = valid_trace()
    ledger = write_batch(tmp_path / "oracle-scores.jsonl", [scores(trace)])
    del trace["response"]
    batch = write_batch(tmp_path / "batch.jsonl", [trace])
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "distill_export.py"), str(batch),
         "--model", "SelfForge-35B", "--oracle-scores", str(ledger), "--json"],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert result.returncode == REFUSE
    assert json.loads(result.stdout)["ok"] is False
    assert not (tmp_path / "distill-sft-35b.jsonl").exists()


def test_family_configs_match_the_five_domain_source_of_truth():
    from selfforge.distill_export import _families

    config = json.loads((ROOT / "configs" / "five-domain.json").read_text())
    for family, entry in _families().items():
        assert entry["model"] == config["models"][family]["model"]
        assert entry["model_type"] == config["models"][family]["model_type"]


# ---------------------------------------------------------------------------
# G21 oracle gate: four passing scores, bound to the rollout bytes
# ---------------------------------------------------------------------------

UNIT_KERNEL = {"verdict": "pass", "verifier": "unit", "task_id": "py-token-ledger"}


def failing_inference(**changes) -> dict:
    trace = valid_trace()
    report = verify_teacher_rollout(trace)
    return {"verdict": "pass", "target": report.target, "token_count": report.token_count,
            "logit_rows": report.logit_rows, "vocab_size": report.vocab_size, **changes}


def test_receipt_records_the_oracle_gate():
    cuda = valid_trace("teacher-cuda")
    metal, unit = valid_trace("teacher-metal", target="metal"), valid_trace("teacher-unit")
    ledger = [scores(cuda), scores(metal), scores(unit, kernel=UNIT_KERNEL)]
    receipt = export_batch([cuda, metal, unit], ["SelfForge-35B"], oracle_scores=ledger)
    canonical = json.dumps(ledger, sort_keys=True, separators=(",", ":")).encode()
    assert receipt["oracles"] == {
        "required": ["kernel", "inference", "rsi", "remnic"],
        "passed": {name: 3 for name in ORACLES},
        "kernel_verifiers": {"cuda": 1, "metal": 1, "unit": 1},
        "scores_sha256": hashlib.sha256(canonical).hexdigest(),
    }


@pytest.mark.parametrize("oracle", ORACLES)
def test_a_rollout_missing_one_oracles_score_refuses_before_anything_is_exported(oracle, tmp_path):
    trace = valid_trace()
    row = scores(trace)
    del row["oracles"][oracle]
    batch = write_batch(tmp_path / "batch.jsonl", [trace])
    ledger = write_batch(tmp_path / "oracle-scores.jsonl", [row])
    with pytest.raises(ValueError, match="exactly one score for each"):
        export_batch(load_batch(batch), ["SelfForge-12B"], oracle_scores=load_oracle_scores(ledger))
    out = tmp_path / "out"
    code, refusal = export_cli(batch, ledger, out)
    assert (code, refusal["ok"], refusal["refuse"]) == (REFUSE, False, REFUSE)
    assert "exactly one score for each of kernel, inference, rsi, remnic" in refusal["error"]
    assert not out.exists()


def test_a_verified_rollout_with_no_ledger_row_refuses_the_run(tmp_path):
    a, b = valid_trace("teacher-a"), valid_trace("teacher-b")
    batch = write_batch(tmp_path / "batch.jsonl", [a, b])
    ledger = write_batch(tmp_path / "oracle-scores.jsonl", [scores(a)])
    with pytest.raises(ValueError, match=(
        r"rollout 'teacher-b' lacks a passing oracle score: no kernel, inference, rsi or remnic oracle score")):
        export_batch(load_batch(batch), ["SelfForge-12B"], oracle_scores=load_oracle_scores(ledger))
    out = tmp_path / "out"
    assert export_cli(batch, ledger, out)[0] == REFUSE and not out.exists()


@pytest.mark.parametrize("oracle, score, reason", [
    ("kernel", {"verdict": "fail", "verifier": "cuda", "task_id": "v5-pub-001",
                "speedup": 2.5, "max_abs_err": 0.0}, "kernel: verdict is 'fail'"),
    ("kernel", {"verdict": "pass", "verifier": "cuda", "task_id": "v5-pub-001",
                "speedup": 0.98, "max_abs_err": 0.0}, "kernel: speedup 0.98 is not a finite speedup of at least 1"),
    ("kernel", {"verdict": "pass", "verifier": "cuda", "task_id": "v5-pub-001",
                "speedup": 2.5, "max_abs_err": -1.0}, "kernel: max_abs_err -1.0 is not a finite non-negative error"),
    ("kernel", {"verdict": "pass", "verifier": "cuda", "task_id": "v5-pub-001", "speedup": 2.5},
     "kernel: a cuda score must hold exactly max_abs_err, speedup, task_id, verdict, verifier"),
    ("kernel", {"verdict": "pass", "verifier": "cuda", "task_id": "v5-pub-001",
                "speedup": float("nan"), "max_abs_err": 0.0},
     "kernel: speedup nan is not a finite speedup of at least 1"),
    ("kernel", {**UNIT_KERNEL, "speedup": 2.5, "max_abs_err": 0.0},
     "kernel: a unit score must hold exactly task_id, verdict, verifier"),
    ("kernel", {"verdict": "pass", "verifier": "rocm", "task_id": "v5-pub-001",
                "speedup": 2.5, "max_abs_err": 0.0}, "kernel: verifier 'rocm' is not one of cuda, metal, unit"),
    ("kernel", {**UNIT_KERNEL, "task_id": " "}, "kernel: task_id ' ' is not a non-empty string"),
    ("kernel", {"verdict": "pass", "verifier": "metal", "task_id": "oa-pub-001",
                "speedup": 2.5, "max_abs_err": 0.0}, "kernel: verifier 'metal' does not match the rollout's 'cuda' target"),
    ("inference", failing_inference(token_count=2), "inference: token_count is 2, but the rollout re-verifies as 3"),
    ("inference", failing_inference(target="metal"), "inference: target is 'metal', but the rollout re-verifies as 'cuda'"),
    ("inference", failing_inference(vocab_size=262_143.0),
     "inference: vocab_size is 262143.0, but the rollout re-verifies as 262144"),
    ("inference", failing_inference(verdict="fail"), "inference: verdict is 'fail'"),
    ("inference", {"verdict": "pass", "token_count": 3, "logit_rows": 3, "vocab_size": 262_144},
     "inference: an inference score must hold exactly verdict, target, token_count, logit_rows, vocab_size"),
    ("rsi", {"verdict": "pass", "finish_reason": "length"},
     "rsi: verdict is pass but finish_reason is 'length': a truncated attempt is not a verified win"),
    ("rsi", {"verdict": "fail", "finish_reason": "stop"}, "rsi: verdict is 'fail'"),
    ("rsi", {"verdict": "pass"}, "rsi: an rsi score must hold exactly verdict, finish_reason"),
    ("remnic", {"verdict": "pass", "records": 0, "bundle_sha256": BUNDLE_SHA256},
     "remnic: records 0 is not a positive count: an export with no record does not verify"),
    ("remnic", {"verdict": "pass", "records": True, "bundle_sha256": BUNDLE_SHA256},
     "remnic: records True is not a positive count: an export with no record does not verify"),
    ("remnic", {"verdict": "pass", "records": 3, "bundle_sha256": "NOT-A-DIGEST"},
     "remnic: bundle_sha256 'NOT-A-DIGEST' is not a lowercase 64-character hex digest"),
    ("remnic", {"verdict": "fail", "records": 3, "bundle_sha256": BUNDLE_SHA256}, "remnic: verdict is 'fail'"),
    ("remnic", {"verdict": "pass", "records": 3}, "remnic: a remnic score must hold exactly verdict, records, bundle_sha256"),
])
def test_each_oracle_refuses_its_own_failure_shapes(oracle, score, reason):
    trace = valid_trace()
    with pytest.raises(ValueError) as excinfo:
        export_batch([trace], ["SelfForge-12B"], oracle_scores=[scores(trace, **{oracle: score})])
    assert str(excinfo.value).endswith(f"rollout 'teacher-0001' lacks a passing oracle score: {reason}")


@pytest.mark.parametrize("oracle", ORACLES)
def test_a_bare_failing_verdict_is_the_headline_reason(oracle):
    """Whatever else the score holds, a failing verdict is what the refusal names."""
    trace = valid_trace()
    with pytest.raises(ValueError) as excinfo:
        export_batch([trace], ["SelfForge-12B"], oracle_scores=[scores(trace, **{oracle: {"verdict": "fail"}})])
    assert str(excinfo.value).endswith(f"lacks a passing oracle score: {oracle}: verdict is 'fail'")


def test_unit_kernel_passes_need_no_measurement_whatever_the_target():
    """The bugfix gauntlet runs on any host, so a unit pass binds to no accelerator."""
    cuda, metal = valid_trace("teacher-cuda"), valid_trace("teacher-metal", target="metal")
    ledger = [scores(cuda, kernel=UNIT_KERNEL), scores(metal, kernel=UNIT_KERNEL)]
    receipt = export_batch([cuda, metal], ["SelfForge-12B"], oracle_scores=ledger)
    assert receipt["ok"] and receipt["oracles"]["kernel_verifiers"] == {"unit": 2}
    # A measured pass from the other accelerator, bound to the right bytes, still refuses.
    wrong_accelerator = scores(metal, kernel={"verdict": "pass", "verifier": "cuda",
                                              "task_id": "v5-pub-001", "speedup": 2.5, "max_abs_err": 0.0})
    with pytest.raises(ValueError, match="kernel: verifier 'cuda' does not match the rollout's 'metal' target"):
        export_batch([metal], ["SelfForge-12B"], oracle_scores=[wrong_accelerator])


def test_every_failing_oracle_is_named_in_one_refusal():
    trace = valid_trace()
    row = scores(trace, kernel={"verdict": "fail"}, rsi={"verdict": "pass", "finish_reason": "length"})
    with pytest.raises(ValueError) as excinfo:
        export_batch([trace], ["SelfForge-12B"], oracle_scores=[row])
    assert str(excinfo.value).endswith(
        "kernel: verdict is 'fail'; rsi: verdict is pass but finish_reason is 'length': "
        "a truncated attempt is not a verified win")


def test_scores_graded_for_other_rollout_bytes_do_not_bind():
    trace = valid_trace()
    graded = scores(trace)
    trace["response"] += " Rewritten after grading."
    trace = seal_teacher_rollout(trace)  # verifies again, as new bytes with a new receipt
    with pytest.raises(ValueError, match="lacks a passing oracle score: the scores were computed "
                                          "for different rollout bytes"):
        export_batch([trace], ["SelfForge-12B"], oracle_scores=[graded])


@pytest.mark.parametrize("break_row, reason", [
    (lambda row: row.update(schema="selfforge-594b-oracle-scores/2"), "schema must be selfforge-594b-oracle-scores/1"),
    (lambda row: row.update(trace_sha256="0" * 63), "trace_sha256 must be a lowercase 64-character hex digest"),
    (lambda row: row.update(trace_id=" "), "trace_id must be a non-empty string"),
    (lambda row: row.update(graded_by="sampler"), "must hold exactly schema, trace_id, trace_sha256, oracles"),
    (lambda row: row["oracles"].update(rsi=None), "rsi score is not an object"),
    (lambda row: row["oracles"].update(remnic=[{"verdict": "pass"}]), "remnic score is not an object"),
])
def test_a_ledger_row_that_cannot_be_trusted_refuses_the_run(break_row, reason):
    row = scores(valid_trace())
    break_row(row)
    with pytest.raises(ValueError, match=reason):
        export_batch([valid_trace()], ["SelfForge-12B"], oracle_scores=[row])


def test_duplicate_and_orphan_ledger_rows_refuse_the_run():
    trace = valid_trace()
    with pytest.raises(ValueError, match="duplicate oracle scores for trace_id 'teacher-0001'"):
        export_batch([trace], ["SelfForge-12B"], oracle_scores=[scores(trace), scores(trace)])
    stranger = valid_trace("teacher-stranger")
    with pytest.raises(ValueError, match="unknown rollout 'teacher-stranger': the ledger does not match the batch"):
        export_batch([trace], ["SelfForge-12B"], oracle_scores=[scores(trace), scores(stranger)])


def test_ledger_rows_for_verifier_rejected_rollouts_are_not_consulted():
    """A corrupt row is never exported, so the failing scores it was given do
    not fail the gate; the row still has to be a well-formed ledger row."""
    corrupt = valid_trace("teacher-corrupt")
    corrupt["logits"][0]["values"][1] = -8.5  # receipt no longer matches
    ok = valid_trace("teacher-ok")
    ledger = [{"schema": ORACLE_SCHEMA, "trace_id": "teacher-corrupt",
               "trace_sha256": corrupt["trace_sha256"],
               "oracles": {name: {"verdict": "fail"} for name in ORACLES}},
              scores(ok)]
    receipt = export_batch([corrupt, ok], ["SelfForge-12B"], oracle_scores=ledger)
    assert (receipt["batch"]["rejected_verifier"], receipt["batch"]["verified"]) == (1, 1)
    assert receipt["oracles"]["passed"] == {name: 1 for name in ORACLES}


def test_cli_requires_the_ledger(tmp_path):
    batch = write_batch(tmp_path / "batch.jsonl", [valid_trace()])
    with pytest.raises(SystemExit) as excinfo:
        main([str(batch), "--model", "both"])
    assert excinfo.value.code == 2  # argparse: --oracle-scores is required, there is no ungated mode
    assert not (tmp_path / "distill-sft-12b.jsonl").exists()


@pytest.mark.parametrize("text, reason", [
    ("", "oracle-score ledger is empty"),
    ('{"schema": "x", "schema": "y"}\n', "duplicate JSON key"),
    ('{"kernel": {"speedup": NaN}}\n', "NaN is not strict JSON"),
    ('{"kernel": {"speedup": Infinity}}\n', "Infinity is not strict JSON"),
    ('{"schema": 1}\n{\n', "line 2 is not strict JSON"),
])
def test_ledger_file_must_be_strict_json(tmp_path, text, reason):
    path = tmp_path / "oracle-scores.jsonl"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=reason):
        load_oracle_scores(path)


def test_ledger_rows_must_be_json_objects(tmp_path):
    path = tmp_path / "oracle-scores.jsonl"
    path.write_text('[1, 2]\n"row"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="oracle scores line 0: not a JSON object"):
        export_batch([valid_trace()], ["SelfForge-12B"], oracle_scores=load_oracle_scores(path))


def test_a_single_pretty_printed_ledger_object_loads(tmp_path):
    path = tmp_path / "oracle-scores.jsonl"
    path.write_text(json.dumps(scores(valid_trace()), indent=2), encoding="utf-8")
    rows = load_oracle_scores(path)
    assert len(rows) == 1 and export_batch([valid_trace()], ["SelfForge-12B"], oracle_scores=rows)["ok"]


# ---------------------------------------------------------------------------
# The committed worked sample: the controls CI runs on every PR
# ---------------------------------------------------------------------------

def sample_rows() -> list[dict]:
    return [json.loads(line) for line in (SAMPLE / "oracle-scores.jsonl").read_text().splitlines()]


def test_committed_sample_exports_byte_identically_beside_its_ledger(tmp_path):
    """Positive control: the sample batch, its ledger and its committed outputs
    agree, SHA256SUMS pins the ledger, and every exported row carries four passes."""
    # SHA256SUMS names the files from the repo root, as `sha256sum -c` expects.
    pins = {name: digest for digest, name in (line.split() for line in (SAMPLE / "SHA256SUMS").read_text().splitlines())}
    assert f"{SAMPLE.relative_to(ROOT)}/oracle-scores.jsonl" in pins
    for name, digest in pins.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    out = tmp_path / "out"
    code, receipt = export_cli(SAMPLE / "verified-rollout-batch.jsonl", SAMPLE / "oracle-scores.jsonl", out)
    committed = json.loads((SAMPLE / "receipt.json").read_text())
    assert code == 0 and receipt["ok"] is True
    assert receipt["oracles"] == committed["oracles"]
    assert committed["oracles"]["passed"] == {name: 4 for name in ORACLES}
    assert committed["oracles"]["kernel_verifiers"] == {"cuda": 2, "metal": 1, "unit": 1}
    for family, slug in (("SelfForge-12B", "12b"), ("SelfForge-35B", "35b")):
        assert receipt["families"][family]["sha256"] == committed["families"][family]["sha256"]
        assert (out / f"distill-sft-{slug}.jsonl").read_bytes() == (SAMPLE / f"distill-sft-{slug}.jsonl").read_bytes()
    for family in ("12b", "35b"):
        for line in (out / f"distill-sft-{family}.jsonl").read_text().splitlines():
            assert json.loads(line)["oracles"] == {name: "pass" for name in ORACLES}


@pytest.mark.parametrize("oracle", ORACLES)
def test_committed_sample_is_refused_the_moment_one_rollout_fails_an_oracle(oracle, tmp_path):
    """Negative control: one failing score on one rollout of the sample, and
    no SFT file may be written."""
    rows = sample_rows()
    rows[2]["oracles"][oracle] = {"verdict": "fail"}  # teacher-metal-0003
    ledger = write_batch(tmp_path / "lacking.jsonl", rows)
    out = tmp_path / "out"
    code, refusal = export_cli(SAMPLE / "verified-rollout-batch.jsonl", ledger, out)
    assert (code, refusal["ok"], refusal["refuse"]) == (REFUSE, False, REFUSE)
    assert "rollout 'teacher-metal-0003' lacks a passing oracle score" in refusal["error"]
    assert f"{oracle}: verdict is 'fail'" in refusal["error"]
    assert not out.exists()


def test_committed_sample_is_refused_when_a_rollout_has_no_scores_at_all(tmp_path):
    rows = sample_rows()
    del rows[2]  # teacher-metal-0003 was never graded
    ledger = write_batch(tmp_path / "lacking.jsonl", rows)
    out = tmp_path / "out"
    code, refusal = export_cli(SAMPLE / "verified-rollout-batch.jsonl", ledger, out)
    assert code == REFUSE
    assert refusal["error"].endswith(
        "rollout 'teacher-metal-0003' lacks a passing oracle score: no kernel, inference, rsi or remnic oracle score")
    assert not out.exists()
