"""Distillation data exporter: verified 594B teacher rollouts -> SFT JSONL.

Covers the fail-closed verification gate, the two pinned token formats
(``gemma4_unified`` for SelfForge-12B, Qwen4 ChatML for SelfForge-35B),
answer-only completion isolation, refuse paths and CLI exit codes. CPU-only
and deterministic; no GPU, network service or teacher checkpoint.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from selfforge.distill_export import (
    GEMMA_EMPTY_THOUGHT,
    ORACLES,
    RECEIPT_SCHEMA,
    REFUSE,
    SCHEMA,
    export_batch,
    failing_oracles,
    four_pass,
    load_batch,
    load_receipts,
    main,
    render_gemma4,
    render_qwen4,
)
from selfforge.teacher_rollout_verifier import (
    INKLING_2_SMALL_594B_MODEL,
    SCHEMA as TRACE_SCHEMA,
    TEACHER_PARAMETER_COUNT,
    seal_teacher_rollout,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

PROMPT = [
    {"role": "user", "content": "Why does MoE routing need capacity factors?"},
]
RESPONSE = "Without it, hot experts saturate their capacity and drop tokens."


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


def passes(traces: list[dict], **override) -> list[dict]:
    """Four-pass oracle receipts bound to each sealed trace by its digest."""
    return [{"schema": RECEIPT_SCHEMA, "verdict": "pass", "trace_id": t["trace_id"],
             "trace_sha256": t["trace_sha256"], "oracles": {o: {"verdict": "pass"} for o in ORACLES}, **override}
            for t in traces]


def export(traces: list[dict], families: list[str], receipts: list[dict] | None = None) -> dict:
    """export_batch with four-pass receipts for every trace unless the test says otherwise."""
    return export_batch(traces, families, oracle_receipts=passes(traces) if receipts is None else receipts)


def write_receipts(path: Path, receipts: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in receipts), encoding="utf-8")
    return path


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
    receipt = export([valid_trace()], ["SelfForge-12B", "SelfForge-35B"])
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
    receipt = export([trace], ["SelfForge-12B"])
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
    receipt = export([valid_trace(reasoning="capacity first")], ["SelfForge-35B"])
    [row] = receipt["families"]["SelfForge-35B"]["rows"]
    assert row["completion"].startswith(f"capacity first</think>\n\n{RESPONSE}<|im_end|>\n")


def test_rejected_and_resealed_malformed_traces_are_skipped_and_counted():
    corrupted = valid_trace("teacher-corrupt")
    corrupted["logits"][0]["values"][1] = -8.5  # receipt no longer matches
    resealed_bad = valid_trace("teacher-semantic")
    resealed_bad["logits"][1]["indices"] = [12, 88, 88290]  # sampled id missing
    resealed_bad = seal_teacher_rollout(resealed_bad)
    receipt = export_batch([corrupted, resealed_bad, valid_trace("teacher-ok")], ["SelfForge-12B"],
                           oracle_receipts=passes([valid_trace("teacher-ok")]))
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
    receipt = export([plain, with_system], ["SelfForge-12B", "SelfForge-35B"])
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
    receipts = write_receipts(tmp_path / "receipts.jsonl", passes([trace]))
    assert main([str(batch), "--model", "SelfForge-12B", "--receipt", str(receipt_path),
                 "--oracle-receipts", str(receipts)]) == REFUSE
    refusal = json.loads(receipt_path.read_text())
    assert refusal["schema"] == SCHEMA and refusal["ok"] is False and refusal["refuse"] == REFUSE


def test_duplicate_trace_id_refuses(tmp_path):
    twins = [valid_trace("dup"), valid_trace("dup", response=RESPONSE + " Again.")]
    assert twins[0]["trace_sha256"] != twins[1]["trace_sha256"]
    batch = write_batch(tmp_path / "batch.jsonl", twins)
    with pytest.raises(ValueError, match="duplicate trace_id"):
        export(load_batch(batch), ["SelfForge-12B"])


def test_batch_without_any_verified_trace_refuses(tmp_path):
    trace = valid_trace()
    trace["tokens"] = [7]
    trace["logits"] = [{"indices": [400, 1523], "values": [1.25, 8.5]}]
    batch = write_batch(tmp_path / "batch.jsonl", [seal_teacher_rollout(trace)])
    with pytest.raises(ValueError, match="no verified rollout traces"):
        export(load_batch(batch), ["SelfForge-12B"])


def test_duplicate_json_key_refuses(tmp_path):
    path = tmp_path / "batch.jsonl"
    path.write_text('{"schema": "x", "schema": "y"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_batch(path)


# ---------------------------------------------------------------------------
# Oracle gate
# ---------------------------------------------------------------------------

def test_no_oracle_receipts_refuses_the_export(tmp_path):
    traces = [valid_trace()]
    with pytest.raises(ValueError, match="no oracle receipts"):
        export_batch(traces, ["SelfForge-12B"])
    batch = write_batch(tmp_path / "batch.jsonl", traces)
    with pytest.raises(SystemExit):  # --oracle-receipts is required
        main([str(batch), "--model", "SelfForge-12B"])


def test_only_rollouts_with_four_oracle_passes_are_exported():
    admitted, unowned, failed, unreceipted = (valid_trace(name) for name in "abcd")
    [unowned_receipt, failed_receipt] = passes([unowned, failed])
    receipts = passes([admitted]) + [
        {**unowned_receipt, "verdict": "fail"},  # four passes, but no reference owns the prompt
        {**failed_receipt, "oracles": {**failed_receipt["oracles"], "kernel": {"verdict": "fail"}}},
    ]
    receipt = export_batch([admitted, unowned, failed, unreceipted], ["SelfForge-12B", "SelfForge-35B"],
                           oracle_receipts=receipts)
    assert receipt["oracle"] == {
        "schema": RECEIPT_SCHEMA, "oracles": list(ORACLES), "receipts": 3, "admitted": 1,
        "excluded": {"no_oracle_receipt": 1, "oracle_fail": 2}, "failing": {"kernel": 1, "verdict": 1}}
    assert receipt["batch"] == {"traces": 4, "verified": 4, "rejected_verifier": 0, "rejection_codes": {}}
    for family in ("SelfForge-12B", "SelfForge-35B"):
        [row] = receipt["families"][family]["rows"]
        assert row["trace_id"] == "a" and row["oracles"] == {o: "pass" for o in ORACLES}


def test_a_receipt_bound_to_another_trace_admits_nothing():
    with pytest.raises(ValueError, match="no rollout passed all four oracles"):
        export_batch([valid_trace("x")], ["SelfForge-12B"], oracle_receipts=passes([valid_trace("y")]))


def test_four_pass_needs_the_schema_the_verdict_and_every_oracle():
    [receipt] = passes([valid_trace()])
    assert four_pass(receipt)
    for mutation in ({"schema": "selfforge-594b-rollout-receipt/1"}, {"verdict": "fail"}, {"oracles": {}},
                     {"oracles": {o: {"verdict": "pass"} for o in ORACLES[:3]}}):
        assert not four_pass({**receipt, **mutation})
    assert failing_oracles({**receipt, "verdict": "fail"}) == ["verdict"]
    assert failing_oracles({**receipt, "oracles": {**receipt["oracles"], "rsi": {"verdict": "fail"}}}) == ["rsi"]


def test_duplicate_receipts_for_one_trace_refuse(tmp_path):
    trace = valid_trace()
    with pytest.raises(ValueError, match="duplicate oracle receipt"):
        export_batch([trace], ["SelfForge-12B"], oracle_receipts=passes([trace]) * 2)
    assert len(load_receipts(write_receipts(tmp_path / "r.jsonl", passes([trace])))) == 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_writes_sft_jsonl_and_receipt_for_both_models(tmp_path):
    batch = write_batch(tmp_path / "batch.jsonl", [
        valid_trace("teacher-a"),
        valid_trace("teacher-b", target="metal", reasoning="hot experts first"),
    ])
    out_dir = tmp_path / "out"
    receipt_path = tmp_path / "receipt.json"
    receipts = write_receipts(tmp_path / "receipts.jsonl", passes(load_batch(batch)))
    code = main([str(batch), "--model", "both", "--out-dir", str(out_dir),
                 "--receipt", str(receipt_path), "--oracle-receipts", str(receipts)])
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
            assert row["oracles"] == {o: "pass" for o in ORACLES}
        assert entry["sha256"]
    assert receipt["oracle"]["admitted"] == 2 and receipt["oracle"]["excluded"] == {}
    twelve = [json.loads(line) for line in
              (out_dir / "distill-sft-12b.jsonl").read_text(encoding="utf-8").splitlines()]
    assert twelve[1]["trace_sha256"] != twelve[0]["trace_sha256"]


def test_cli_export_is_deterministic(tmp_path):
    traces = [valid_trace(f"teacher-{n}") for n in range(3)]
    digests = set()
    for run in range(2):
        out_dir = tmp_path / f"run{run}"
        batch = write_batch(tmp_path / f"batch{run}.jsonl", traces)
        receipts = write_receipts(tmp_path / f"receipts{run}.jsonl", passes(traces))
        code = main([str(batch), "--model", "both", "--out-dir", str(out_dir),
                     "--oracle-receipts", str(receipts)])
        assert code == 0
        for slug in ("12b", "35b"):
            digests.add((slug, (out_dir / f"distill-sft-{slug}.jsonl").read_bytes()))
    assert len(digests) == 2  # one distinct payload per family


def test_scripts_wrapper_exits_44_on_an_unusable_batch(tmp_path):
    trace = valid_trace()
    del trace["response"]
    batch = write_batch(tmp_path / "batch.jsonl", [trace])
    receipts = write_receipts(tmp_path / "receipts.jsonl", passes([trace]))
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "distill_export.py"), str(batch),
         "--model", "SelfForge-35B", "--json", "--oracle-receipts", str(receipts)],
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
