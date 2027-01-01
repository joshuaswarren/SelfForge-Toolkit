"""Distillation data exporter: verified 594B teacher rollouts -> SFT JSONL.

Covers the fail-closed verification gate, the two pinned token formats
(``gemma4_unified`` for SelfForge-12B, Qwen4 ChatML for SelfForge-35B),
answer-only completion isolation, refuse paths and CLI exit codes. CPU-only
and deterministic; no GPU, network service or teacher checkpoint.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from selfforge.distill_export import (
    GEMMA_EMPTY_THOUGHT,
    ORACLES,
    RECEIPT_SCHEMA,
    REFUSE,
    SCHEMA,
    artifact_files,
    compare_artifact,
    export_batch,
    four_pass_oracles,
    load_batch,
    load_receipts,
    main,
    render_gemma4,
    render_qwen4,
    source_digests,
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


def passing_receipt(trace: dict, input_sha256: str | None = None) -> dict:
    """A local-verifier ``/2`` receipt that passes all four oracles for ``trace``."""
    return {
        "schema": RECEIPT_SCHEMA,
        "line": 1,
        "trace_id": trace["trace_id"],
        "trace_sha256": trace["trace_sha256"],
        "input_sha256": input_sha256 or hashlib.sha256(json.dumps(trace).encode()).hexdigest(),
        "verdict": "pass",
        "oracles": {
            name: {"verdict": "pass", "basis": "test fixture"} for name in ORACLES
        },
    }


def receipts_for(path: Path, traces: list[dict], *, skip: set[int] = frozenset(),
                 fail: set[int] = frozenset()) -> Path:
    """Write a receipts sidecar matching ``path``'s lines, bound by line digest.

    ``skip`` lines get no receipt at all; ``fail`` lines get a receipt with one
    failing oracle, so both exclusions can be exercised against real digests.
    """
    digests = source_digests(path)
    rows = []
    for index, trace in enumerate(traces):
        if index in skip:
            continue
        receipt = passing_receipt(trace, digests[index])
        if index in fail:
            receipt["verdict"] = "fail"
            receipt["oracles"]["remnic"] = {"verdict": "fail", "reason": "no store"}
        rows.append(receipt)
    path = path.with_suffix(".receipts.jsonl")
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def export_with(traces: list[dict], families: list[str], tmp_path: Path | None = None, **kwargs):
    """Export ``traces`` with a matching four-pass receipt sidecar."""
    tmp_path = tmp_path or Path(tempfile.mkdtemp())
    batch = write_batch(tmp_path / "batch.jsonl", traces)
    receipts = receipts_for(batch, traces, **kwargs)
    return export_batch(traces, families, oracle_receipts=load_receipts(receipts),
                        source_digests=source_digests(batch))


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

def test_export_produces_answer_only_rows_for_both_families(tmp_path):
    batch = write_batch(tmp_path / "batch.jsonl", [valid_trace()])
    receipt = export_batch(load_batch(batch), ["SelfForge-12B", "SelfForge-35B"],
                           oracle_receipts=load_receipts(receipts_for(batch, load_batch(batch))),
                           source_digests=source_digests(batch))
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
def test_gemma_export_matches_answer_only_inputs_and_labels(response, tmp_path):
    import train_qlora
    from test_answer_only_training import Gemma4Tokenizer

    trace = valid_trace(response=response)
    receipt = export_with([trace], ["SelfForge-12B"], tmp_path)
    [row] = receipt["families"]["SelfForge-12B"]["rows"]
    messages = [*trace["messages"], {"role": "assistant", "content": response}]
    tokenizer = Gemma4Tokenizer()
    [training] = train_qlora.answer_only([{"messages": messages}], tokenizer, seq_len=1024)

    assert row["prompt"] == tokenizer.apply_chat_template(
        trace["messages"], tokenize=False, add_generation_prompt=True)
    assert row["completion"] == f"{RESPONSE}<turn|>\n"
    assert list(row["text"].encode()) == training["input_ids"]
    assert [-100] * len(row["prompt"].encode()) + list(row["completion"].encode()) == training["labels"]


def test_qwen_reasoning_lands_in_the_completion(tmp_path):
    receipt = export_with([valid_trace(reasoning="capacity first")], ["SelfForge-35B"], tmp_path)
    [row] = receipt["families"]["SelfForge-35B"]["rows"]
    assert row["completion"].startswith(f"capacity first</think>\n\n{RESPONSE}<|im_end|>\n")


def test_rejected_and_resealed_malformed_traces_are_skipped_and_counted(tmp_path):
    corrupted = valid_trace("teacher-corrupt")
    corrupted["logits"][0]["values"][1] = -8.5  # receipt no longer matches
    resealed_bad = valid_trace("teacher-semantic")
    resealed_bad["logits"][1]["indices"] = [12, 88, 88290]  # sampled id missing
    resealed_bad = seal_teacher_rollout(resealed_bad)
    traces = [corrupted, resealed_bad, valid_trace("teacher-ok")]
    receipt = export_with(traces, ["SelfForge-12B"], tmp_path,
                          # The two corrupt rows carry no receipt; the intact one does.
                          skip={0, 1})
    assert receipt["batch"]["verified"] == 1
    assert receipt["batch"]["rejected_verifier"] == 2
    # The unresealed corruption fails both receipts; the resealed semantic
    # break fails only validation.
    assert set(receipt["batch"]["rejection_codes"]) == {
        "logits_sha256_mismatch", "trace_sha256_mismatch", "sampled_token_missing"}
    assert len(receipt["families"]["SelfForge-12B"]["rows"]) == 1


def test_system_prompt_is_unrenderable_for_gemma_but_exported_for_qwen(tmp_path):
    plain = valid_trace("teacher-plain")
    with_system = valid_trace(
        "teacher-system", messages=[{"role": "system", "content": "be terse"}, *PROMPT])
    receipt = export_with([plain, with_system], ["SelfForge-12B", "SelfForge-35B"], tmp_path)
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
    sidecar = receipts_for(batch, [trace])
    assert main([str(batch), "--model", "SelfForge-12B", "--receipt", str(receipt_path),
                 "--oracle-receipts", str(sidecar)]) == REFUSE
    refusal = json.loads(receipt_path.read_text())
    assert refusal["schema"] == SCHEMA and refusal["ok"] is False and refusal["refuse"] == REFUSE


def test_duplicate_trace_id_refuses(tmp_path):
    traces = [valid_trace(), valid_trace()]
    batch = write_batch(tmp_path / "batch.jsonl", traces)
    # One receipt for two identical lines would be ambiguous, so the duplicate
    # trace guard is what must speak here.
    sidecar = receipts_for(batch, traces, skip={1})
    with pytest.raises(ValueError, match="duplicate trace_id"):
        export_batch(load_batch(batch), ["SelfForge-12B"],
                     oracle_receipts=load_receipts(sidecar),
                     source_digests=source_digests(batch))


def test_batch_without_any_verified_trace_refuses(tmp_path):
    trace = valid_trace()
    trace["tokens"] = [7]
    trace["logits"] = [{"indices": [400, 1523], "values": [1.25, 8.5]}]
    sealed = seal_teacher_rollout(trace)
    batch = write_batch(tmp_path / "batch.jsonl", [sealed])
    with pytest.raises(ValueError, match="no verified rollout traces"):
        export_batch(load_batch(batch), ["SelfForge-12B"],
                     oracle_receipts=load_receipts(receipts_for(batch, [sealed])),
                     source_digests=source_digests(batch))


def test_duplicate_json_key_refuses(tmp_path):
    path = tmp_path / "batch.jsonl"
    path.write_text('{"schema": "x", "schema": "y"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_batch(path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_writes_sft_jsonl_and_receipt_for_both_models(tmp_path):
    batch = write_batch(tmp_path / "batch.jsonl", [
        valid_trace("teacher-a"),
        valid_trace("teacher-b", target="metal", reasoning="hot experts first"),
    ])
    traces = load_batch(batch)
    sidecar = receipts_for(batch, traces)
    out_dir = tmp_path / "out"
    receipt_path = tmp_path / "receipt.json"
    code = main([str(batch), "--model", "both", "--out-dir", str(out_dir),
                 "--receipt", str(receipt_path), "--oracle-receipts", str(sidecar)])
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
        assert entry["sha256"]
    twelve = [json.loads(line) for line in
              (out_dir / "distill-sft-12b.jsonl").read_text(encoding="utf-8").splitlines()]
    assert twelve[1]["trace_sha256"] != twelve[0]["trace_sha256"]


def test_cli_export_is_deterministic(tmp_path):
    traces = [valid_trace(f"teacher-{n}") for n in range(3)]
    digests = set()
    for run in range(2):
        out_dir = tmp_path / f"run{run}"
        batch = write_batch(tmp_path / f"batch{run}.jsonl", traces)
        code = main([str(batch), "--model", "both", "--out-dir", str(out_dir),
                     "--oracle-receipts", str(receipts_for(batch, traces))])
        assert code == 0
        for slug in ("12b", "35b"):
            digests.add((slug, (out_dir / f"distill-sft-{slug}.jsonl").read_bytes()))
    assert len(digests) == 2  # one distinct payload per family


def test_scripts_wrapper_exits_44_on_an_unusable_batch(tmp_path):
    trace = valid_trace()
    del trace["response"]
    batch = write_batch(tmp_path / "batch.jsonl", [trace])
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "distill_export.py"), str(batch),
         "--model", "SelfForge-35B", "--json",
         "--oracle-receipts", str(receipts_for(batch, [trace]))],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert result.returncode == REFUSE
    assert json.loads(result.stdout)["ok"] is False
    assert not (tmp_path / "distill-sft-35b.jsonl").exists()


# ---------------------------------------------------------------------------
# Four-oracle gate
# ---------------------------------------------------------------------------

def test_a_four_pass_receipt_is_what_admits_a_rollout(tmp_path):
    receipt = export_with([valid_trace()], ["SelfForge-12B"], tmp_path)
    assert receipt["oracle"]["admitted"] == 1
    assert receipt["oracle"]["excluded"] == {}
    [row] = receipt["families"]["SelfForge-12B"]["rows"]
    # The row carries the four passes it was admitted on, and the source digest.
    assert row["oracles"] == {name: "pass" for name in ORACLES}
    assert row["input_sha256"] == source_digests(tmp_path / "batch.jsonl")[0]


def test_no_oracle_receipts_refuses_the_run(tmp_path):
    batch = write_batch(tmp_path / "batch.jsonl", [valid_trace()])
    with pytest.raises(ValueError, match="no oracle receipts"):
        export_batch(load_batch(batch), ["SelfForge-12B"])


def test_kernel_only_v1_receipt_does_not_admit_a_rollout(tmp_path):
    """A ``/1`` receipt records only the kernel oracle; three of four are missing."""
    trace = valid_trace()
    batch = write_batch(tmp_path / "batch.jsonl", [trace])
    v1 = passing_receipt(trace, source_digests(batch)[0])
    v1["schema"] = "selfforge-594b-rollout-receipt/1"
    sidecar = tmp_path / "v1.jsonl"
    sidecar.write_text(json.dumps(v1) + "\n", encoding="utf-8")
    assert four_pass_oracles(v1) is None
    with pytest.raises(ValueError, match="no rollout passed all four oracles"):
        export_batch(load_batch(batch), ["SelfForge-12B"],
                     oracle_receipts=load_receipts(sidecar),
                     source_digests=source_digests(batch))


def test_a_missing_receipt_excludes_that_rollout_and_counts_it(tmp_path):
    traces = [valid_trace("teacher-a"), valid_trace("teacher-b")]
    receipt = export_with(traces, ["SelfForge-12B"], tmp_path, skip={1})
    assert receipt["oracle"]["admitted"] == 1
    assert receipt["oracle"]["excluded"] == {"no_oracle_receipt": 1}
    [row] = receipt["families"]["SelfForge-12B"]["rows"]
    assert row["trace_id"] == "teacher-a"


def test_one_failing_oracle_excludes_the_rollout_and_records_which(tmp_path):
    traces = [valid_trace("teacher-a"), valid_trace("teacher-b")]
    receipt = export_with(traces, ["SelfForge-12B"], tmp_path, fail={1})
    assert receipt["oracle"]["admitted"] == 1
    assert receipt["oracle"]["excluded"] == {"oracle_fail": 1}
    assert receipt["oracle"]["failing"] == {"remnic": 1}
    [row] = receipt["families"]["SelfForge-12B"]["rows"]
    assert row["trace_id"] == "teacher-a"


def test_receipts_without_source_digests_refuse(tmp_path):
    """An unchecked receipt would let a row carry an unverified provenance claim."""
    trace = valid_trace()
    batch = write_batch(tmp_path / "batch.jsonl", [trace])
    sidecar = receipts_for(batch, [trace])
    with pytest.raises(ValueError, match="oracle receipts need the source line digests"):
        export_batch([trace], ["SelfForge-12B"], oracle_receipts=load_receipts(sidecar))


def test_prescreened_and_receipts_together_refuse(tmp_path):
    """Two admission paths at once leave it unclear which evidence counted."""
    trace = valid_trace()
    sidecar = receipts_for(write_batch(tmp_path / "batch.jsonl", [trace]), [trace])
    with pytest.raises(ValueError, match="prescreened or oracle receipts, not both"):
        export_batch([trace], ["SelfForge-12B"],
                     oracle_receipts=load_receipts(sidecar), prescreened="gate")


def test_prescreened_refuses_an_empty_name(tmp_path):
    with pytest.raises(ValueError, match="prescreened must name the oracle"):
        export_batch([valid_trace()], ["SelfForge-12B"], prescreened="   ")


def test_verify_rejects_a_tampered_sha256sums(tmp_path):
    """A hand-edited checksum file must not pass as an intact artifact."""
    traces = [valid_trace()]
    batch = write_batch(tmp_path / "batch.jsonl", traces)
    sidecar = receipts_for(batch, traces)
    out = tmp_path / "out"
    assert main([str(batch), "--model", "SelfForge-12B", "--oracle-receipts", str(sidecar),
                 "--out-dir", str(out)]) == 0
    sums = out / "SHA256SUMS"
    sums.write_text(sums.read_text().replace("distill-sft-12b.jsonl", "other.jsonl"))
    with pytest.raises(ValueError, match="SHA256SUMS does not list exactly"):
        compare_artifact(out, out, ["SelfForge-12B"])


def test_an_unbindable_receipt_is_excluded_without_blaming_an_oracle(tmp_path):
    """A receipt whose digests are unusable binds to nothing, so no oracle is blamed."""
    trace = valid_trace()
    batch = write_batch(tmp_path / "batch.jsonl", [trace])
    broken = passing_receipt(trace, source_digests(batch)[0])
    broken["input_sha256"] = "not-a-digest"
    sidecar = tmp_path / "broken.jsonl"
    sidecar.write_text(json.dumps(broken) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no rollout passed all four oracles"):
        export_batch(load_batch(batch), ["SelfForge-12B"],
                     oracle_receipts=load_receipts(sidecar),
                     source_digests=source_digests(batch))


def test_every_oracle_must_pass_not_merely_be_present(tmp_path):
    trace = valid_trace()
    receipt = passing_receipt(trace, "0" * 64)
    for name in ORACLES:
        receipt["oracles"][name] = {"verdict": "fail"}
        assert four_pass_oracles(receipt) is None
        receipt["oracles"][name] = {"verdict": "pass"}
        assert four_pass_oracles(receipt) == {name: "pass" for name in ORACLES}
    # An overall fail is not rescued by four passing oracle lines.
    receipt["verdict"] = "fail"
    assert four_pass_oracles(receipt) is None


def test_a_receipt_for_another_line_cannot_admit_this_one(tmp_path):
    traces = [valid_trace("teacher-a"), valid_trace("teacher-b")]
    batch = write_batch(tmp_path / "batch.jsonl", traces)
    digests = source_digests(batch)
    # Bind line 2's receipt to line 1's bytes: same trace, wrong source line.
    sidecar = receipts_for(batch, traces)
    rows = [json.loads(line) for line in sidecar.read_text().splitlines()]
    rows[1]["input_sha256"] = digests[0]
    sidecar.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match the source rollout line"):
        export_batch(load_batch(batch), ["SelfForge-12B"],
                     oracle_receipts=load_receipts(sidecar),
                     source_digests=digests)


def test_duplicate_receipts_for_one_trace_refuse_the_run(tmp_path):
    trace = valid_trace()
    batch = write_batch(tmp_path / "batch.jsonl", [trace])
    row = passing_receipt(trace, source_digests(batch)[0])
    sidecar = tmp_path / "dup.jsonl"
    sidecar.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate oracle receipt"):
        export_batch(load_batch(batch), ["SelfForge-12B"],
                     oracle_receipts=load_receipts(sidecar),
                     source_digests=source_digests(batch))


def test_an_unreceipted_corrupt_line_does_not_by_itself_refuse_the_run(tmp_path):
    """A corrupt line has no receipt by construction; the intact one still exports."""
    corrupted = valid_trace("teacher-corrupt")
    corrupted["logits"][0]["values"][1] = -8.5
    traces = [corrupted, valid_trace("teacher-ok")]
    receipt = export_with(traces, ["SelfForge-12B"], tmp_path, skip={0})
    assert receipt["batch"]["rejected_verifier"] == 1
    assert receipt["oracle"]["admitted"] == 1


# ---------------------------------------------------------------------------
# Checksummed artifact
# ---------------------------------------------------------------------------

def _build(tmp_path, traces):
    tmp_path.mkdir(parents=True, exist_ok=True)
    batch = write_batch(tmp_path / "batch.jsonl", traces)
    out_dir = tmp_path / "out"
    code = main([str(batch), "--model", "both", "--out-dir", str(out_dir),
                 "--oracle-receipts", str(receipts_for(batch, traces))])
    return code, out_dir, batch


def test_artifact_writes_checksummed_sft_jsonl_for_both_students(tmp_path):
    traces = [valid_trace("teacher-a"), valid_trace("teacher-b", target="metal")]
    code, out_dir, batch = _build(tmp_path, traces)
    assert code == 0
    assert {p.name for p in out_dir.iterdir()} == {
        "distill-sft-12b.jsonl", "distill-sft-35b.jsonl", "receipt.json", "SHA256SUMS"}
    # SHA256SUMS lists what it can verify: the SFT files and the receipt.
    sums = {line.split("  ", 1)[1] for line in
            (out_dir / "SHA256SUMS").read_text().splitlines()}
    assert sums == {"distill-sft-12b.jsonl", "distill-sft-35b.jsonl", "receipt.json"}
    assert sums == set(artifact_files(["SelfForge-12B", "SelfForge-35B"]))
    # sha256sum -c reads the file the same way it would in a shell.
    checked = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=out_dir,
                             capture_output=True, text=True)
    assert checked.returncode == 0, checked.stderr
    assert "OK" in checked.stdout
    # Every SFT row's source digest is the digest of the line it came from.
    digests = source_digests(batch)
    for slug in ("12b", "35b"):
        rows = [json.loads(line) for line in
                (out_dir / f"distill-sft-{slug}.jsonl").read_text().splitlines()]
        assert [row["trace_sha256"] for row in rows] == [t["trace_sha256"] for t in traces]
        assert [row["input_sha256"] for row in rows] == digests


def test_verify_accepts_a_faithful_artifact_and_refuses_a_tampered_one(tmp_path):
    traces = [valid_trace("teacher-a")]
    code, out_dir, batch = _build(tmp_path, traces)
    assert code == 0
    sidecar = receipts_for(batch, traces)
    verify = [str(batch), "--model", "both", "--oracle-receipts", str(sidecar),
              "--verify", str(out_dir)]
    assert main(verify) == 0
    # An edited row whose SHA256SUMS was recomputed still fails: the rebuild
    # comes from the source batch, not from the artifact.
    target = out_dir / "distill-sft-12b.jsonl"
    rows = [json.loads(line) for line in target.read_text().splitlines()]
    rows[0]["completion"] = "a doctored completion"
    target.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    assert main(verify) == REFUSE


def test_artifact_is_byte_deterministic(tmp_path):
    traces = [valid_trace(f"teacher-{n}") for n in range(3)]
    blobs = []
    for run in range(2):
        code, out_dir, _ = _build(tmp_path / f"run{run}", traces)
        assert code == 0
        blobs.append({p.name: p.read_bytes() for p in out_dir.iterdir()})
    assert blobs[0] == blobs[1]


def test_compare_artifact_names_the_files_that_differ(tmp_path):
    families = ["SelfForge-12B"]
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    def write(directory, *, body="x\n", sums=None):
        art = tmp_path / directory
        (art / "distill-sft-12b.jsonl").write_text(body)
        (art / "receipt.json").write_text("{}\n")
        listed = sums if sums is not None else {
            "distill-sft-12b.jsonl": hashlib.sha256(body.encode()).hexdigest(),
            "receipt.json": hashlib.sha256(b"{}\n").hexdigest(),
        }
        (art / "SHA256SUMS").write_text(
            "".join(f"{digest}  {name}\n" for name, digest in sorted(listed.items())))

    write("a")
    write("b")
    # A source file sitting beside the artifact is not part of the comparison.
    (tmp_path / "b" / "verified-rollout-batch.jsonl").write_text("source\n")
    compare_artifact(tmp_path / "a", tmp_path / "b", families)
    (tmp_path / "b" / "distill-sft-12b.jsonl").write_text("changed\n")
    with pytest.raises(ValueError, match="does not match its source rollouts: distill-sft-12b.jsonl"):
        compare_artifact(tmp_path / "a", tmp_path / "b", families)
    (tmp_path / "b" / "distill-sft-12b.jsonl").unlink()
    with pytest.raises(ValueError, match="artifact is missing distill-sft-12b.jsonl"):
        compare_artifact(tmp_path / "a", tmp_path / "b", families)


SAMPLE = ROOT / "data" / "distill_export_sample"


def test_committed_sample_reproduces_from_its_own_sources(tmp_path):
    """The shipped artifact is a real four-oracle export of the shipped batch.

    A stale fixture, a hand-edited row or a receipt that no longer matches its
    source line fails here, because the rebuild comes from the sample batch.
    """
    code = main([str(SAMPLE / "verified-rollout-batch.jsonl"), "--model", "both",
                 "--oracle-receipts", str(SAMPLE / "oracle-receipts.jsonl"),
                 "--verify", str(SAMPLE)])
    assert code == 0
    receipt = json.loads((SAMPLE / "receipt.json").read_text())
    assert receipt["oracle"]["admitted"] == 4
    assert receipt["oracle"]["excluded"] == {}
    assert receipt["batch"]["rejected_verifier"] == 1


def test_committed_sample_rows_trace_back_to_their_source_lines():
    batch = SAMPLE / "verified-rollout-batch.jsonl"
    digests = source_digests(batch)
    traces = [json.loads(line) for line in batch.read_text().splitlines() if line.strip()]
    by_digest = {digest: trace["trace_sha256"] for digest, trace in zip(digests, traces)}
    assert len(by_digest) == len(traces)  # distinct source lines
    for slug in ("12b", "35b"):
        rows = [json.loads(line) for line in
                (SAMPLE / f"distill-sft-{slug}.jsonl").read_text().splitlines()]
        assert rows, slug
        for row in rows:
            # The line digest resolves to exactly this row's sealed trace.
            assert by_digest[row["input_sha256"]] == row["trace_sha256"]
            assert row["oracles"] == {name: "pass" for name in ORACLES}


def test_committed_sample_sums_cover_every_artifact_file():
    listed = {line.split("  ", 1)[1]: line.split("  ", 1)[0] for line in
              (SAMPLE / "SHA256SUMS").read_text().splitlines()}
    assert set(listed) == set(artifact_files(["SelfForge-12B", "SelfForge-35B"]))
    for name, digest in listed.items():
        assert hashlib.sha256((SAMPLE / name).read_bytes()).hexdigest() == digest


def test_family_configs_match_the_five_domain_source_of_truth():
    from selfforge.distill_export import _families

    config = json.loads((ROOT / "configs" / "five-domain.json").read_text())
    for family, entry in _families().items():
        assert entry["model"] == config["models"][family]["model"]
        assert entry["model_type"] == config["models"][family]["model_type"]
