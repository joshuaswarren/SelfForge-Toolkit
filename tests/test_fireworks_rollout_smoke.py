"""Offline proof of the G21 rollout smoke: loader screening, free-run evidence, refusals.

No SDK, no sockets: the Fireworks SDK and the control-plane connection are
mocked exactly as in tests/test_fireworks_free.py, and the tokenizer is the
deterministic byte stand-in. Every response in a side_effect list models one
control-plane read: each ``validate_session`` consumes a session read and a
run read.
"""

import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call
from http.client import HTTPResponse

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fireworks_rollout_smoke as smoke  # noqa: E402
from selfforge import fireworks_free as fw  # noqa: E402

MODEL = "accounts/fireworks/models/inkling-2-small"
SESSION = {
    "name": "accounts/test/trainingSessions/ts-123",
    "state": "READY",
    "baseModel": MODEL,
}
RUN = {
    "name": "accounts/test/trainingRuns/run-456",
    "sourceTrainingSessionId": "ts-123",
    "state": "READY",
    "baseModel": MODEL,
    "trainingTier": "free",
}
CHECKPOINT = "accounts/test/run-456/g21smoke"
PROMPT_A = "Explain how a fused kernel schedules one thread block per tile and why that helps"
PROMPT_B = "Describe how a warp reduces shared memory bank conflicts on a modern GPU architecture"
REPLY_A = "It interleaves the loads with the multiply-accumulate work so latency hides."
LEAK = "The barber who shaves every barber in town does not shave himself, ever, anywhere."
TASKS = [
    {"id": "task-a", "prompt": PROMPT_A, "response": "stub answer one for the pool"},
    {"id": "task-b", "prompt": PROMPT_B, "response": "stub answer two for the pool"},
]
TRAIN = [
    {"id": "train-1", "text": "Backpropagation accumulates gradients across microbatches before the optimizer step"},
    {"id": "train-2", "text": "The alignment of the tile shape decides how many memory transactions each warp issues"},
]


def response(body, *headers, status=200):
    raw = "\r\n".join([f"HTTP/1.1 {status} test", *headers, "", json.dumps(body)])
    sock = Mock()
    sock.makefile.return_value = BytesIO(raw.encode())
    result = HTTPResponse(sock)
    result.begin()
    return result


def validated(*, tier="free", state="READY"):
    run = {**RUN, "trainingTier": tier, "state": state}
    return [response(SESSION), response(run)]


def reply_ids(text):
    return list(text.encode("utf-8"))


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setenv("FIREWORKS_FREE_API_KEY", "fw_dedicated")
    monkeypatch.setenv("FIREWORKS_API_KEY", "fw_general")
    for var in ("FIREWORKS_API_KEY_FILE", "FIREWORKS_CREDENTIAL_CMD", "FIREWORKS_TRAINING_TIER"):
        monkeypatch.delenv(var, raising=False)
    sdk = Mock()
    sdk.types = SimpleNamespace(
        ModelInput=SimpleNamespace(from_ints=staticmethod(lambda ids: list(ids))),
        SamplingParams=lambda **kw: kw,
    )
    monkeypatch.setitem(sys.modules, "fireworks.training.sdk", sdk)
    service = sdk.FiretitanServiceClient.return_value
    service.training_session_name = SESSION["name"]
    trainer = service.create_lora_training_client.return_value
    trainer.run_name = RUN["name"]
    trainer.save_weights_for_sampler.return_value = SimpleNamespace(
        result=lambda: SimpleNamespace(path=CHECKPOINT)
    )
    sampling = Mock()
    sampling.sample.side_effect = (
        lambda prompt, num_samples, sampling_params: SimpleNamespace(
            result=lambda: SimpleNamespace(
                sequences=[SimpleNamespace(tokens=reply_ids(REPLY_A))]
            )
        )
    )
    sampling.sample.ids_seen = []
    service.create_sampling_client.return_value = sampling
    https = Mock()
    monkeypatch.setattr(fw, "HTTPSConnection", https)
    conn = https.return_value
    # Fresh response objects: a consumed HTTPResponse cannot be read twice.
    conn.getresponse.side_effect = [item for _ in range(8) for item in validated()]
    return SimpleNamespace(
        sdk=sdk, service=service, trainer=trainer, sampling=sampling, https=https, conn=conn
    )


@pytest.fixture
def files(tmp_path):
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(
        "".join(json.dumps(row) + "\n" for row in TASKS), encoding="utf-8"
    )
    train = tmp_path / "train.jsonl"
    train.write_text(
        "".join(json.dumps(row) + "\n" for row in TRAIN), encoding="utf-8"
    )
    return SimpleNamespace(tasks=tasks, train=train)


def test_smoke_samples_two_rollouts_with_free_evidence(api, files, tmp_path, capsys):
    argv = ["--tasks", str(files.tasks), "--train", str(files.train),
            "--tokenizer", "byte", "--count", "2", "--seed", "7"]
    assert smoke.main(argv) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["schema"] == "selfforge-fireworks-rollout-smoke/1"
    assert receipt["model"] == MODEL
    assert receipt["requests"] == receipt["rollouts"] == receipt["count"] == 2
    assert receipt["contaminated"] == 0 and receipt["ok"] is True
    assert receipt["checkpoint"] == CHECKPOINT
    # The seeded pick is stable, and the draws follow it in order.
    assert [row["row_id"] for row in receipt["draws"]] == receipt["tasks"]["picked_ids"]
    assert sorted(receipt["tasks"]["picked_ids"]) == ["task-a", "task-b"]
    prompt_by_id = {"task-a": PROMPT_A, "task-b": PROMPT_B}
    for row in receipt["draws"]:
        assert row["prompt_digest"] == hashlib.sha256(prompt_by_id[row["row_id"]].encode()).hexdigest()
        assert row["contaminated"] is False
        request = row["request"]
        assert request["prompt_tokens"] == len(prompt_by_id[row["row_id"]].encode("utf-8"))
        assert request["sampling_params"]["max_tokens"] == 256
        assert request["pre"]["run"]["trainingTier"] == "free"
        assert request["post"]["run"]["trainingTier"] == "free"
        assert request["post"]["run"]["state"] == "READY"
    # One request per rollout, each from this run's own snapshot.
    assert api.sampling.sample.call_count == 2
    assert [c.kwargs["num_samples"] for c in api.sampling.sample.call_args_list] == [1, 1]
    assert api.service.create_sampling_client.call_args.kwargs["model_path"] == CHECKPOINT
    api.service.delete_training_session.assert_called_once_with()
    # No prompt or reply text, and no key, may appear in the receipt.
    blob = json.dumps(receipt)
    assert PROMPT_A not in blob and REPLY_A not in blob and "fw_dedicated" not in blob


def test_every_request_is_bracketed_by_control_plane_reads(api, files):
    api.conn.getresponse.side_effect = (
        validated()  # client init
        + validated() + validated()  # save checkpoint, revalidating after the save
        + validated()  # sampler open
        + validated() + validated()  # draw 1 pre/post
    )
    argv = ["--tasks", str(files.tasks), "--train", str(files.train),
            "--tokenizer", "byte", "--count", "1", "--seed", "7"]
    assert smoke.main(argv) == 0
    # Six validate_session calls (init, save x2, open, draw pre/post), two reads each.
    assert api.conn.request.call_count == 12
    assert api.conn.request.call_args_list[0] == call(
        "GET", "/v1/" + SESSION["name"], headers={"Authorization": "Bearer fw_dedicated"}
    )
    assert api.conn.request.call_args_list[-1] == call(
        "GET", "/v1/" + RUN["name"], headers={"Authorization": "Bearer fw_dedicated"}
    )


def test_contaminated_reply_fails_the_smoke(api, files, tmp_path, capsys):
    api.conn.getresponse.side_effect = [item for _ in range(6) for item in validated()]
    train = tmp_path / "leaky.jsonl"
    train.write_text(json.dumps({"id": "leak", "text": LEAK + " and more"}), encoding="utf-8")
    api.sampling.sample.side_effect = (
        lambda prompt, num_samples, sampling_params: SimpleNamespace(
            result=lambda: SimpleNamespace(
                sequences=[SimpleNamespace(tokens=reply_ids(LEAK))]
            )
        )
    )
    argv = ["--tasks", str(files.tasks), "--train", str(train),
            "--tokenizer", "byte", "--count", "1", "--seed", "7"]
    assert smoke.main(argv) == 1
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["contaminated"] == 1 and receipt["ok"] is False
    assert receipt["draws"][0]["contaminated"] is True
    assert receipt["draws"][0]["overlap"]


def test_paid_tier_at_draw_time_refuses(api, files, capsys):
    paid = {**RUN, "trainingTier": "paid"}
    api.conn.getresponse.side_effect = (
        validated()  # client init
        + validated() + validated()  # save checkpoint
        + validated()  # sampler open
        + [response(SESSION), response(paid)]  # draw 1 pre-read vetoes
    )
    argv = ["--tasks", str(files.tasks), "--train", str(files.train),
            "--tokenizer", "byte", "--count", "1", "--seed", "7"]
    assert smoke.main(argv) == 3
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["ok"] is False and "free-tier refusal" in receipt["error"]
    assert "draws" not in receipt
    api.sampling.sample.assert_not_called()
    api.service.delete_training_session.assert_called_once_with()


def test_screen_only_needs_no_key_and_no_sdk(files, monkeypatch, capsys):
    monkeypatch.delenv("FIREWORKS_FREE_API_KEY", raising=False)
    monkeypatch.delitem(sys.modules, "fireworks.training.sdk", raising=False)
    argv = ["--tasks", str(files.tasks), "--train", str(files.train),
            "--tokenizer", "byte", "--count", "2", "--seed", "7", "--screen-only"]
    assert smoke.main(argv) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["mode"] == "screen-only" and receipt["ok"] is True
    assert receipt["tasks"]["usable"] == 2
    assert receipt["tasks"]["picked_ids"] == ["task-b", "task-a"]
    assert receipt["train"]["rows"] == 2


def test_too_few_clean_prompts_refuse_before_the_model(files, capsys):
    argv = ["--tasks", str(files.tasks), "--train", str(files.train),
            "--tokenizer", "byte", "--count", "3", "--seed", "7"]
    assert smoke.main(argv) == 2
    receipt = json.loads(capsys.readouterr().out)
    assert "clean, screened rollout prompts" in receipt["error"]


def test_contaminated_pool_refuses_without_a_client(files, tmp_path, capsys):
    leaky = tmp_path / "leaky.jsonl"
    leaky.write_text(
        "".join(json.dumps({**row, "response": LEAK}) + "\n" for row in TASKS),
        encoding="utf-8",
    )
    train = tmp_path / "leak.jsonl"
    train.write_text(json.dumps({"id": "leak", "text": LEAK}), encoding="utf-8")
    argv = ["--tasks", str(leaky), "--train", str(train),
            "--tokenizer", "byte", "--count", "1", "--seed", "7"]
    assert smoke.main(argv) == 2
    assert "clean, screened rollout prompts" in json.loads(capsys.readouterr().out)["error"]


def test_checkpoint_of_another_run_is_refused(api):
    with fw.FireworksFreeClient(base_model=MODEL) as client:
        with pytest.raises(fw.FreeTierError, match="not this active free run"):
            client.rollout_sampler("accounts/other/run-999/g21smoke", cap=2)


def test_sampler_cap_and_closed_client_refuse(api):
    api.conn.getresponse.side_effect = (
        validated()  # client init
        + validated() + validated()  # save checkpoint
        + validated()  # sampler open
        + validated() + validated()  # the one allowed draw
    )
    with fw.FireworksFreeClient(base_model=MODEL) as client:
        checkpoint = client.save_sampler_checkpoint("g21smoke")
        sampler = client.rollout_sampler(checkpoint, cap=1)
        ids = reply_ids(PROMPT_A)
        draw = sampler.sample(ids, max_tokens=8)
        assert draw["rollout_tokens"] == len(REPLY_A.encode("utf-8"))
        with pytest.raises(fw.FreeTierError, match="Rollout cap reached"):
            sampler.sample(ids)
        sampler.close()
        sampler.close()  # idempotent
        assert client._closed is False
    with pytest.raises(fw.FreeTierError, match="closed"):
        sampler.sample(ids)


def test_stop_reason_rides_along_as_evidence(api, files, capsys):
    api.sampling.sample.side_effect = (
        lambda prompt, num_samples, sampling_params: SimpleNamespace(
            result=lambda: SimpleNamespace(
                sequences=[SimpleNamespace(tokens=reply_ids(REPLY_A), stop_reason="stop")]
            )
        )
    )
    argv = ["--tasks", str(files.tasks), "--train", str(files.train),
            "--tokenizer", "byte", "--count", "1", "--seed", "7"]
    assert smoke.main(argv) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["draws"][0]["request"]["stop_reason"] == "stop"


def test_real_sdk_response_shapes_resolve():
    """The resolver reads the installed SDK's own result classes, when present."""
    pytest.importorskip("fireworks.training.sdk")
    import numpy as np
    from fireworks.training.sdk import FiretitanSampleResponse, FiretitanSampledSequence
    from fireworks.training.sdk.types import SampledSequence

    reply = FiretitanSampleResponse(
        sequences=[
            FiretitanSampledSequence(stop_reason="stop", tokens_np=np.array([9, 8, 7], dtype=np.int32)),
        ]
    )
    tokens, stop = fw._rollout_tokens(reply)
    assert tokens == [9, 8, 7] and stop == "stop"
    # One request is one rollout: zero or several sequences refuse.
    with pytest.raises(fw.FreeTierError, match="exactly one sampled sequence"):
        fw._rollout_tokens(FiretitanSampleResponse(sequences=[]))
    with pytest.raises(fw.FreeTierError, match="exactly one sampled sequence"):
        fw._rollout_tokens(
            FiretitanSampleResponse(
                sequences=[
                    SampledSequence(stop_reason="stop", tokens_np=np.array([1], dtype=np.int32)),
                    SampledSequence(stop_reason="stop", tokens_np=np.array([2], dtype=np.int32)),
                ]
            )
        )


def test_bad_tokenizer_spec_refuses(files, capsys):
    argv = ["--tasks", str(files.tasks), "--train", str(files.train),
            "--tokenizer", "gpt2", "--count", "1"]
    assert smoke.main(argv) == 2
    assert "--tokenizer must be" in json.loads(capsys.readouterr().out)["error"]


def test_receipt_lands_on_out_path(api, files, tmp_path, capsys):
    out = tmp_path / "receipts" / "smoke.json"
    argv = ["--tasks", str(files.tasks), "--train", str(files.train),
            "--tokenizer", "byte", "--count", "1", "--seed", "7", "--out", str(out)]
    assert smoke.main(argv) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["ok"] is True
