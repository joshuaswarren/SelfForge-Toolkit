"""Training-only Fireworks Serverless client (optional fireworks-ai[training-sdk]>=1.2.49).

Set FIREWORKS_FREE_API_KEY to a dedicated Fireworks key. Fireworks keys do
not encode a tier: the immutable tier of each run determines its price.
Never fall back to FIREWORKS_API_KEY or expose the underlying SDK clients.

    with FireworksFreeClient() as client:
        output = client.forward_backward(batch, "cross_entropy").result()
        client.optim_step(params).result()

See https://docs.fireworks.ai/fine-tuning/training-api/free-training
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal
from http.client import HTTPSConnection
import json
import os
import re
from time import monotonic
from typing import NoReturn

# Exclusive UTC cutoff, conservative relative to the advertised "through January 7".
FIREWORKS_FREE_PROMO_END = date(2027, 1, 7)
# From the cutoff on, Fireworks bills at paid rates. A release that leaned on the
# free tier must then say what its paid fallback costs, and it must be $0.
PAID_FALLBACK_REQUIREMENT = "the release needs a $0 paid fallback"

_HOST = "api.fireworks.ai"
_FREE_MODELS = (
    "accounts/fireworks/models/glm-5p3-flash",
    "accounts/fireworks/models/inkling-2-small",
)


class FreeTierError(RuntimeError):
    """The requested operation cannot be verified as free."""


def free_promo_active(today: date | None = None) -> bool:
    """Whether the free-training promo is still on; ``today`` defaults to the UTC clock."""
    if today is None:
        today = datetime.now(UTC).date()
    return today < FIREWORKS_FREE_PROMO_END


def is_zero_paid_fallback(value: object) -> bool:
    """Require unsigned exact zero; a float may have lost positive digits."""
    if isinstance(value, Decimal):
        return value.is_zero() and not value.is_signed()
    return type(value) is int and value == 0


def free_training_available(base_model: str, today: date | None = None) -> bool:
    return base_model in _FREE_MODELS and free_promo_active(today)


def _require_free_training(base_model: str, today: date | None = None) -> None:
    if not free_training_available(base_model, today):
        raise FreeTierError("Model ineligible or free training promo expired")


def training_client_kwargs(
    base_model: str, rank: int, alpha: int | None = None
) -> dict[str, object]:
    """Exact keyword arguments for the SDK's free LoRA training client factory."""
    kwargs = {"base_model": base_model, "rank": rank, "training_tier": "free"}
    if alpha is not None:
        kwargs["alpha"] = alpha
    return kwargs


def plan_free_training_request(
    base_model: str = _FREE_MODELS[0],
    *,
    rank: int = 32,
    alpha: int | None = None,
    today: date | None = None,
    dataset: dict | None = None,
) -> dict[str, object]:
    """Offline invocation plan for one free training run, or a pre-connect refusal.

    The scheduled-trigger dry run uses this to prove which Fireworks API client
    call would be made without opening a network connection. It applies the same
    model and promo-expiry gate as ``FireworksFreeClient`` before returning the
    exact factory arguments the real client uses. ``dataset`` is recorded in the
    plan when given: what ``forward_backward`` would draw its batches from (the
    scheduled trigger names the local trace harvest), never passed to the factory.
    """
    _require_free_training(base_model, today)
    plan: dict[str, object] = {
        "api_client": "fireworks.training.sdk.FiretitanServiceClient",
        "base_url": f"https://{_HOST}/training/v1/serverless",
        "method": "create_lora_training_client",
        "kwargs": training_client_kwargs(base_model, rank, alpha),
        "training_calls": ["forward_backward", "optim_step"],
    }
    if dataset is not None:
        plan["dataset"] = dataset
    return plan


def issue_plan_invocation(plan: dict[str, object], service) -> tuple[object, list[str]]:
    """Dispatch a dry-run plan against an already-connected service.

    The scheduled-trigger dry run hands this an offline fake or mock; the real
    client dispatches the identical ``create_lora_training_client`` call inside
    ``FireworksFreeClient``. Returns the trainer and the names of its bound
    training methods, so the dry run proves the invocation wiring without
    opening a network connection or passing bogus training payloads.
    """
    if plan.get("api_client") != "fireworks.training.sdk.FiretitanServiceClient":
        raise ValueError("unknown api_client in the invocation plan")
    if plan.get("method") != "create_lora_training_client":
        raise ValueError("unknown method in the invocation plan")
    if not callable(getattr(service, "create_lora_training_client", None)):
        raise ValueError("service does not offer create_lora_training_client")
    trainer = service.create_lora_training_client(**plan["kwargs"])
    calls = []
    for name in plan["training_calls"]:
        if not callable(getattr(trainer, name, None)):
            raise ValueError(f"trainer does not offer {name}")
        calls.append(name)
    return trainer, calls


def _connect(key: str):
    # Lazy import: local training and tests do not need the Fireworks SDK.
    from fireworks.training.sdk import FiretitanServiceClient

    return FiretitanServiceClient(
        api_key=key, base_url=f"https://{_HOST}/training/v1/serverless"
    )


def _read_resource(name: str, key: str) -> dict:
    # The SDK's high-level accessors discard the HTTP headers. Use the fixed
    # control-plane host directly, without redirects, retries or a billing probe.
    connection = HTTPSConnection(_HOST, timeout=10)
    try:
        connection.request(
            "GET", f"/v1/{name}", headers={"Authorization": f"Bearer {key}"}
        )
        with connection.getresponse() as response:
            if response.status != 200:
                raise FreeTierError(
                    f"Fireworks validation failed (HTTP {response.status})"
                )
            # Optional gateway signals can veto, never authorize. getheader
            # coalesces duplicate values, which also fail these strict checks.
            for header, expected in (
                ("Fireworks-Training-Tier", "free"),
                ("X-Fireworks-Training-Tier", "free"),
                ("X-Fireworks-Session-Status", "active"),
            ):
                value = response.getheader(header)
                if value is not None and value.lower() != expected:
                    raise FreeTierError(f"Conflicting Fireworks header: {header}")
            cost = response.getheader("X-Fireworks-Cost-USD")
            if cost is not None and not re.fullmatch(r"0+(?:\.0+)?", cost):
                raise FreeTierError("Expected a zero USD cost")
            resource = json.load(response)
    finally:
        connection.close()
    if not isinstance(resource, dict) or resource.get("name") != name:
        raise FreeTierError("Mismatched Fireworks resource")
    return resource


def remaining_seconds(deadline: float) -> float:
    """Check a monotonic step deadline after validation and before SDK calls."""
    seconds = deadline - monotonic()
    if seconds <= 0:
        raise FreeTierError("Fireworks training step timed out")
    return seconds


class FireworksFreeClient:
    """Own a fresh session with exactly one explicitly free LoRA run."""

    def __init__(
        self, base_model: str = _FREE_MODELS[0], *, rank: int = 32, alpha: int | None = None
    ):
        key = os.environ.get("FIREWORKS_FREE_API_KEY", "")
        if not re.fullmatch(r"fw_[!-~]+", key):
            raise FreeTierError(
                "Set FIREWORKS_FREE_API_KEY to a dedicated Fireworks key"
            )
        # The SDK can refresh even an explicitly supplied key from a file.
        if os.getenv("FIREWORKS_API_KEY_FILE") or os.getenv("FIREWORKS_CREDENTIAL_CMD"):
            raise FreeTierError("Disable alternate Fireworks credential sources")
        if os.environ.get("FIREWORKS_TRAINING_TIER", "free") != "free":
            raise FreeTierError("FIREWORKS_TRAINING_TIER must be free")
        _require_free_training(base_model)

        self._key = key
        self._model = base_model
        self._closed = False
        self._service = _connect(key)
        try:
            _require_free_training(base_model)
            self._training = self._service.create_lora_training_client(
                **training_client_kwargs(base_model, rank, alpha)
            )
            self._session = self._service.training_session_name
            self._run = self._training.run_name
            self.validate_session()
        except BaseException:
            self.close()
            raise

    def validate_session(self, *, deadline: float | None = None) -> None:
        """Require a live session and a $0 run, not just a valid account key.

        GetTrainingRun.trainingTier=free is the documented zero-price
        contract, not a measurement of the account's accrued spend. An empty
        tier means paid. A READY session alone can also contain paid runs.
        """
        if self._closed:
            raise FreeTierError("Fireworks session is closed")
        _require_free_training(self._model)
        if deadline is not None:
            remaining_seconds(deadline)
        if (
            self._service.training_session_name != self._session
            or self._training.run_name != self._run
        ):
            raise FreeTierError("Fireworks session or run changed")
        match = re.fullmatch(
            r"accounts/([a-z0-9-]+)/trainingSessions/(ts-[a-z0-9-]+)",
            self._session or "",
        )
        if not match or not re.fullmatch(
            rf"accounts/{match[1]}/trainingRuns/run-[a-z0-9-]+", self._run or ""
        ):
            raise FreeTierError("Missing or invalid Fireworks session/run identity")
        self._validate_resources(match[2])
        # Control-plane round trips can cross the UTC cutoff or step deadline.
        _require_free_training(self._model)
        if deadline is not None:
            remaining_seconds(deadline)

    def _validate_resources(self, session_id: str) -> None:
        session = _read_resource(self._session, self._key)
        if session.get("state") != "READY" or session.get("baseModel") != self._model:
            raise FreeTierError("Fireworks session not active for the requested model")
        run = _read_resource(self._run, self._key)
        if (
            run.get("state") != "READY"
            or run.get("trainingTier") != "free"
            or run.get("sourceTrainingSessionId") != session_id
            or run.get("baseModel") != self._model
        ):
            raise FreeTierError("No active, zero-cost run bound to this session")

    def forward_backward(self, data, loss_fn, loss_fn_config=None, *, deadline=None):
        self.validate_session(deadline=deadline)
        return self._training.forward_backward(data, loss_fn, loss_fn_config)

    def optim_step(self, optim_params, *, deadline=None):
        self.validate_session(deadline=deadline)
        return self._training.optim_step(optim_params)

    def sample(self, *args, **kwargs) -> NoReturn:
        # Even a saved free-run checkpoint becomes paid after expiry. A
        # preflight check cannot enforce the tier atomically at dispatch.
        raise FreeTierError("Sampling disabled: Fireworks may bill sampler requests")

    create_sampling_client = sample
    save_weights_and_get_sampling_client = sample

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._service.delete_training_session()
            finally:
                self._service.close()

    def __enter__(self) -> FireworksFreeClient:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
