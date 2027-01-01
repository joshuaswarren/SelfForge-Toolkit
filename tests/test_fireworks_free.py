"""Exercise the free-only boundary without installing the SDK or calling Fireworks."""

from dataclasses import replace
from datetime import UTC, date, datetime
from http.client import HTTPResponse
from io import BytesIO
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from selfforge import fireworks_594b as g21
from selfforge import fireworks_free as fw

MODEL = "accounts/fireworks/models/glm-5p3-flash"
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


def response(body, *headers, status=200):
    # Use the real header parser, including case folding and duplicate handling.
    raw = "\r\n".join([f"HTTP/1.1 {status} test", *headers, "", json.dumps(body)])
    sock = Mock()
    sock.makefile.return_value = BytesIO(raw.encode())
    result = HTTPResponse(sock)
    result.begin()
    return result


@pytest.fixture
def api(monkeypatch):
    clock = Mock()
    clock.now.return_value = datetime(2027, 1, 6, tzinfo=UTC)
    monkeypatch.setattr(fw, "datetime", clock)
    monkeypatch.setenv("FIREWORKS_FREE_API_KEY", "fw_dedicated")
    monkeypatch.setenv("FIREWORKS_API_KEY", "fw_general")
    for var in (
        "FIREWORKS_API_KEY_FILE",
        "FIREWORKS_CREDENTIAL_CMD",
        "FIREWORKS_TRAINING_TIER",
    ):
        monkeypatch.delenv(var, raising=False)
    sdk = Mock()
    monkeypatch.setitem(sys.modules, "fireworks.training.sdk", sdk)
    service = sdk.FiretitanServiceClient.return_value
    service.training_session_name = SESSION["name"]
    trainer = service.create_lora_training_client.return_value
    trainer.run_name = RUN["name"]
    https = Mock()
    monkeypatch.setattr(fw, "HTTPSConnection", https)
    conn = https.return_value
    conn.getresponse.side_effect = [response(SESSION), response(RUN)]
    return SimpleNamespace(
        sdk=sdk, service=service, trainer=trainer, https=https, conn=conn, clock=clock
    )


def test_midnight_stops_training_and_blocks_new_sessions_before_connect(api):
    with fw.FireworksFreeClient() as client:
        api.clock.now.return_value = datetime(2027, 1, 7, tzinfo=UTC)
        with pytest.raises(fw.FreeTierError, match="promo"):
            client.optim_step("params")
        api.trainer.optim_step.assert_not_called()
    with pytest.raises(fw.FreeTierError, match="promo"):
        fw.FireworksFreeClient()
    api.sdk.FiretitanServiceClient.assert_called_once()
    api.service.delete_training_session.assert_called_once()


def test_expiry_during_network_checks_stops_dispatch(api):
    def delayed_responses():
        yield response(SESSION)
        api.clock.now.return_value = datetime(2027, 1, 7, tzinfo=UTC)
        yield response(RUN)

    with fw.FireworksFreeClient() as client:
        api.conn.getresponse.side_effect = delayed_responses()
        with pytest.raises(fw.FreeTierError, match="promo"):
            client.forward_backward([], "cross_entropy")
        api.trainer.forward_backward.assert_not_called()



# ---------------------------------------------------------------------------
# G43: free_promo_active() is the clock half of free_training_available() and
# the check the promotion gates (selfforge.rsi gate, promote_flagship.py)
# consult; an explicit date overrides the clock for them.
# ---------------------------------------------------------------------------

def test_free_promo_active_is_the_clock_half_of_free_training_available(api):
    assert fw.FIREWORKS_FREE_PROMO_END == date(2027, 1, 7)
    assert fw.free_promo_active() is True  # the fixture clock: 2027-01-06 UTC
    api.clock.now.return_value = datetime(2027, 1, 7, tzinfo=UTC)
    assert fw.free_promo_active() is False
    assert fw.free_training_available(MODEL) is False


@pytest.mark.parametrize(
    "today, active",
    [(date(2026, 12, 31), True), (date(2027, 1, 6), True),
     (date(2027, 1, 7), False), (date(2027, 1, 8), False)],
)
def test_free_promo_active_takes_an_explicit_date(api, today, active):
    assert fw.free_promo_active(today) is active


def test_free_training_request_plan_is_the_exact_client_invocation(api):
    plan = fw.plan_free_training_request(MODEL, rank=16, today=date(2027, 1, 6))
    assert plan == {
        "api_client": "fireworks.training.sdk.FiretitanServiceClient",
        "base_url": "https://api.fireworks.ai/training/v1/serverless",
        "method": "create_lora_training_client",
        "kwargs": {"base_model": MODEL, "rank": 16, "training_tier": "free"},
        "training_calls": ["forward_backward", "optim_step"],
    }
    api.sdk.FiretitanServiceClient.assert_not_called()
    api.https.assert_not_called()
    with pytest.raises(fw.FreeTierError, match="promo expired"):
        fw.plan_free_training_request(MODEL, today=date(2027, 1, 7))
    api.sdk.FiretitanServiceClient.assert_not_called()
    api.https.assert_not_called()


def test_the_plan_carries_a_dataset_only_when_given(api):
    dataset = {"kind": "local-trace-harvest", "files": [{"path": "traces.jsonl", "sha256": "0" * 64}]}
    plan = fw.plan_free_training_request(MODEL, today=date(2027, 1, 6), dataset=dataset)
    assert plan["dataset"] == dataset
    assert plan["kwargs"] == fw.training_client_kwargs(MODEL, 32)
    assert "dataset" not in fw.plan_free_training_request(MODEL, today=date(2027, 1, 6))
    with pytest.raises(fw.FreeTierError, match="promo expired"):  # the gate comes before the dataset is named
        fw.plan_free_training_request(MODEL, today=date(2027, 1, 7), dataset=dataset)
    api.sdk.FiretitanServiceClient.assert_not_called()
    api.https.assert_not_called()


def test_issue_plan_invocation_dispatches_the_planned_calls(api):
    class Trainer:
        def forward_backward(self):
            raise AssertionError("dry run must not execute training")

        def optim_step(self):
            raise AssertionError("dry run must not execute training")

    class Service:
        def __init__(self):
            self.kwargs = None
            self.trainer = Trainer()

        def create_lora_training_client(self, **kwargs):
            self.kwargs = kwargs
            return self.trainer

    plan = fw.plan_free_training_request(MODEL, rank=8, today=date(2027, 1, 6))
    service = Service()
    trainer, calls = fw.issue_plan_invocation(plan, service)
    assert service.kwargs == plan["kwargs"] == {
        "base_model": MODEL, "rank": 8, "training_tier": "free"
    }
    assert trainer is service.trainer
    assert calls == ["forward_backward", "optim_step"]
    api.sdk.FiretitanServiceClient.assert_not_called()
    api.https.assert_not_called()
    with pytest.raises(ValueError, match="unknown api_client"):
        fw.issue_plan_invocation(plan | {"api_client": "other"}, service)
    with pytest.raises(ValueError, match="does not offer"):
        fw.issue_plan_invocation(plan | {"training_calls": ["sample"]}, service)


def test_only_explicit_free_run_and_dedicated_key(api):
    api.conn.getresponse.side_effect = [
        response(SESSION, "X-Fireworks-Session-Status: ACTIVE"),
        response(RUN, "Fireworks-Training-Tier: free", "x-fireworks-cost-usd: 0.000"),
    ]
    with fw.FireworksFreeClient(rank=16) as client:
        api.sdk.FiretitanServiceClient.assert_called_once_with(
            api_key="fw_dedicated",
            base_url="https://api.fireworks.ai/training/v1/serverless",
        )
        api.service.create_lora_training_client.assert_called_once_with(
            base_model=MODEL, rank=16, training_tier="free"
        )
        api.https.assert_called_with("api.fireworks.ai", timeout=10)
        assert api.conn.request.call_args_list == [
            call(
                "GET",
                "/v1/" + obj["name"],
                headers={"Authorization": "Bearer fw_dedicated"},
            )
            for obj in (SESSION, RUN)
        ]
        assert "fw_dedicated" not in repr(client)
    with pytest.raises(fw.FreeTierError, match="closed"):
        client.validate_session()
    client.close()
    api.service.delete_training_session.assert_called_once_with()
    api.service.close.assert_called_once_with()


@pytest.mark.parametrize(
    "var,value",
    [
        ("FIREWORKS_FREE_API_KEY", None),
        ("FIREWORKS_FREE_API_KEY", "  "),
        ("FIREWORKS_FREE_API_KEY", "fw_bad\nkey"),
        ("FIREWORKS_TRAINING_TIER", "paid"),
        ("FIREWORKS_API_KEY_FILE", "alternate-key"),
        ("FIREWORKS_CREDENTIAL_CMD", "other-credentials"),
    ],
)
def test_no_credential_or_tier_fallback(api, monkeypatch, var, value):
    if value is None:
        monkeypatch.delenv(var)
    else:
        monkeypatch.setenv(var, value)
    with pytest.raises(fw.FreeTierError):
        fw.FireworksFreeClient()
    api.sdk.FiretitanServiceClient.assert_not_called()
    api.https.assert_not_called()


def test_no_unapproved_model_or_paid_retry(api):
    with pytest.raises(fw.FreeTierError):
        fw.FireworksFreeClient("accounts/test/models/paid")
    api.sdk.FiretitanServiceClient.assert_not_called()
    api.service.create_lora_training_client.side_effect = RuntimeError(
        "free quota full"
    )
    with pytest.raises(RuntimeError, match="free quota full"):
        fw.FireworksFreeClient()
    assert api.service.create_lora_training_client.call_count == 1
    api.service.close.assert_called_once_with()


@pytest.mark.parametrize(
    "headers",
    [
        ["X-Fireworks-Session-Status: expired"],
        ["fireworks-training-tier: paid"],
        ["X-Fireworks-Training-Tier: paid"],
        ["X-Fireworks-Cost-USD: 0.000000000000001"],
        ["X-Fireworks-Cost-USD: 1e-999"],
        ["X-Fireworks-Cost-USD: NaN"],
        ["X-Fireworks-Cost-USD:"],
        ["X-Fireworks-Cost-USD: 0", "x-fireworks-cost-usd: 1"],
    ],
)
def test_contradictory_or_ambiguous_headers_veto_free_run(api, headers):
    api.conn.getresponse.side_effect = [response(SESSION), response(RUN, *headers)]
    with pytest.raises(fw.FreeTierError):
        fw.FireworksFreeClient()
    api.service.delete_training_session.assert_called_once_with()
    api.service.close.assert_called_once_with()


@pytest.mark.parametrize(
    "session,run",
    [
        (SESSION | {"state": "DELETING"}, RUN),
        (SESSION | {"name": "other"}, RUN),
        (SESSION, RUN | {"state": "EXPIRED"}),
        (SESSION, RUN | {"baseModel": "other"}),
        (SESSION, RUN | {"sourceTrainingSessionId": "ts-other"}),
        (SESSION, RUN | {"trainingTier": "paid"}),
        (SESSION, RUN | {"trainingTier": ""}),
        (SESSION, {k: v for k, v in RUN.items() if k != "trainingTier"}),
    ],
)
def test_headers_never_sufficient_to_authorize(api, session, run):
    headers = ("Fireworks-Training-Tier: free", "X-Fireworks-Cost-USD: 0")
    api.conn.getresponse.side_effect = [
        response(session, *headers),
        response(run, *headers),
    ]
    with pytest.raises(fw.FreeTierError):
        fw.FireworksFreeClient()


@pytest.mark.parametrize(
    "name", [None, "accounts/other/trainingRuns/run-456", "../run-456"]
)
def test_reject_unbound_or_cross_account_run_before_lookup(api, name):
    api.trainer.run_name = name
    with pytest.raises(fw.FreeTierError, match="identity"):
        fw.FireworksFreeClient()
    api.https.assert_not_called()


def test_never_reuse_validation_for_a_different_run(api):
    with fw.FireworksFreeClient() as client:
        api.trainer.run_name = "accounts/test/trainingRuns/run-789"
        with pytest.raises(fw.FreeTierError, match="changed"):
            client.optim_step("params")
        api.trainer.optim_step.assert_not_called()


@pytest.mark.parametrize("status", [302, 401, 404, 500])
def test_no_redirect_or_error_fallback(api, status):
    api.conn.getresponse.side_effect = [response(SESSION, status=status)]
    with pytest.raises(fw.FreeTierError, match=str(status)):
        fw.FireworksFreeClient()
    api.conn.request.assert_called_once()
    api.conn.close.assert_called_once()


def test_recheck_before_each_training_operation(api):
    with fw.FireworksFreeClient() as client:
        api.conn.getresponse.side_effect = [
            response(SESSION),
            response(RUN),
            response(SESSION),
            response(RUN),
            response(SESSION | {"state": "EXPIRED"}),
            response(SESSION),
            response(RUN, "X-Fireworks-Cost-USD: 1"),
        ]
        client.forward_backward([], "cross_entropy")
        client.optim_step("params")
        with pytest.raises(fw.FreeTierError, match="not active"):
            client.forward_backward([], "cross_entropy")
        with pytest.raises(fw.FreeTierError, match="zero USD"):
            client.optim_step("params")
        api.trainer.forward_backward.assert_called_once_with([], "cross_entropy", None)
        api.trainer.optim_step.assert_called_once_with("params")


def test_no_sampling_even_with_a_fresh_free_session(api):
    with fw.FireworksFreeClient() as client:
        for attempt in (
            lambda: client.sample("prompt"),
            lambda: client.create_sampling_client(base_model=MODEL),
            lambda: client.create_sampling_client(model_path="test/run-456/saved"),
            lambda: client.save_weights_and_get_sampling_client(kind="inflight"),
        ):
            with pytest.raises(fw.FreeTierError, match="Sampling disabled"):
                attempt()
        assert api.conn.request.call_count == 2
        assert api.trainer.method_calls == []
        assert [c[0] for c in api.service.method_calls] == [
            "create_lora_training_client"
        ]


def _batch(*lengths):
    return [SimpleNamespace(model_input=SimpleNamespace(length=n)) for n in lengths]


@pytest.fixture
def inkling(api, monkeypatch):
    # One session, checked before each operation, as in the SDK wrapper.
    resources = (SESSION | {"baseModel": g21.MODEL}, RUN | {"baseModel": g21.MODEL})
    api.conn.getresponse.side_effect = (response(obj) for obj in resources * 9)
    api.elapsed = 0
    monkeypatch.setattr(fw, "monotonic", lambda: api.elapsed)
    return api


def test_594b_full_token_budget_fits_one_free_session_without_sampling(inkling):
    cfg = g21.load_config()
    assert (cfg.lora_rank, cfg.lora_alpha) == (16, 32)
    assert cfg.max_tokens == 16384 == cfg.max_steps * cfg.tokens_per_step
    assert cfg.max_steps * cfg.step_timeout_seconds == 480 < g21.SESSION_SECONDS == 600
    assert "Jan 7 2027" in g21.CONFIG.read_text()
    assert cfg.sampling is False
    plan = cfg.plan(today=date(2027, 1, 6))
    assert plan["kwargs"] == {
        "base_model": "accounts/fireworks/models/inkling-2-small",
        "training_tier": "free", "rank": 16, "alpha": 32,
    }
    assert plan["training_calls"] == ["forward_backward", "optim_step"]

    def wait(*, timeout):
        assert timeout == 120
        inkling.elapsed += 100
        return "output"

    def update(*, timeout):
        assert timeout == 20  # optimizer shares the step's remaining time
        inkling.elapsed += 19

    inkling.trainer.forward_backward.return_value.result.side_effect = wait
    inkling.trainer.optim_step.return_value.result.side_effect = update
    batch = _batch(1024, 3072)
    assert cfg.train([batch] * 4, "params") == ["output"] * 4
    assert inkling.service.method_calls == [
        call.create_lora_training_client(**plan["kwargs"]),
        call.delete_training_session(), call.close(),
    ]
    assert inkling.trainer.method_calls == [
        call.forward_backward(batch, "cross_entropy", None), call.optim_step("params")
    ] * 4


@pytest.mark.parametrize("change", [
    {"training_tier": "paid"}, {"sampling": True}, {"sampling": 0}, {"base_model": MODEL},
    {"lora_rank": 0}, {"lora_rank": 32}, {"lora_alpha": 64}, {"max_tokens": True},
    {"max_tokens": 16385},  # one more token needs a fifth slot, reaching the cutoff
    {"tokens_per_step": 0}, {"tokens_per_step": 8192}, {"step_timeout_seconds": 150},
])
def test_594b_invalid_preset_fails_before_connect(api, change):
    with pytest.raises(fw.FreeTierError):
        replace(g21.load_config(), **change)
    api.sdk.FiretitanServiceClient.assert_not_called()


def test_594b_rejects_oversize_batches_or_short_promo_before_connect(api):
    cfg = replace(g21.load_config(), max_tokens=4097)
    assert cfg.max_steps == 2
    for batches in ([_batch(4096, 1)], [_batch(4096), _batch(2)], [_batch(1)] * 3,
                    [_batch(-1, 2)], [_batch(True)], [[]], []):
        with pytest.raises(fw.FreeTierError):
            cfg.train(batches, "params")
    api.clock.now.return_value = datetime(2027, 1, 6, 23, 56, tzinfo=UTC)
    with pytest.raises(fw.FreeTierError, match="promo"):
        cfg.train([_batch(4096), _batch(1)], "params")
    with pytest.raises(fw.FreeTierError, match="promo"):
        cfg.plan(today=date(2027, 1, 7))
    api.sdk.FiretitanServiceClient.assert_not_called()
    api.https.assert_not_called()


def test_594b_setup_eats_session_window_and_blocks_first_step(inkling):
    def slow_setup(**kwargs):
        inkling.elapsed = 480
        return inkling.trainer

    inkling.service.create_lora_training_client.side_effect = slow_setup
    with pytest.raises(fw.FreeTierError, match="No time"):
        g21.load_config().train([_batch(1)], "params")
    assert inkling.trainer.method_calls == []
    inkling.service.delete_training_session.assert_called_once()


def test_594b_timeout_closes_the_session_without_retrying_or_sampling(inkling):
    inkling.trainer.forward_backward.return_value.result.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        g21.load_config().train([_batch(1), _batch(1)], "params")
    assert [c[0] for c in inkling.trainer.method_calls] == ["forward_backward"]
    assert [c[0] for c in inkling.service.method_calls] == [
        "create_lora_training_client", "delete_training_session", "close"
    ]


def test_594b_step_timeout_during_revalidation_blocks_optimizer(inkling):
    responses = inkling.conn.getresponse.side_effect

    def delayed():
        for i, resource in enumerate(responses):
            if i == 5:  # last resource read before optim_step
                inkling.elapsed = 120
            yield resource

    inkling.conn.getresponse.side_effect = delayed()
    with pytest.raises(fw.FreeTierError, match="timed out"):
        g21.load_config().train([_batch(4096)], "params")
    inkling.trainer.forward_backward.assert_called_once()
    inkling.trainer.optim_step.assert_not_called()
    inkling.service.delete_training_session.assert_called_once()
