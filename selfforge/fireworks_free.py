"""Free-tier Fireworks serverless client (optional fireworks-ai[training-sdk]>=1.2.49).

Set FIREWORKS_FREE_API_KEY to a dedicated Fireworks key. Fireworks keys do
not encode a tier: the immutable tier of each run determines its price.
Never fall back to FIREWORKS_API_KEY or expose the underlying SDK clients.

    with FireworksFreeClient() as client:
        output = client.forward_backward(batch, "cross_entropy").result()
        client.optim_step(params).result()

Rollout sampling is free only from the active free run's own checkpoint;
the raw sampling shortcut stays refused, and ``rollout_sampler`` brackets
every request with a live control-plane re-read of the run:

    snapshot = client.save_sampler_checkpoint("rollouts")
    sampler = client.rollout_sampler(snapshot, cap=10)
    draw = sampler.sample(tokenizer.encode(prompt))

See https://docs.fireworks.ai/fine-tuning/training-api/free-training
"""

from __future__ import annotations

from http.client import HTTPSConnection
import hashlib
import json
import os
import re
from collections.abc import Sequence
from typing import NoReturn

_HOST = "api.fireworks.ai"
_FREE_MODELS = (
    "accounts/fireworks/models/glm-5p3-flash",
    "accounts/fireworks/models/inkling-2-small",
)


class FreeTierError(RuntimeError):
    """The requested operation cannot be verified as free."""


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


class FireworksFreeClient:
    """Own a fresh session with exactly one explicitly free LoRA run."""

    def __init__(self, base_model: str = _FREE_MODELS[0], *, rank: int = 32):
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
        if base_model not in _FREE_MODELS:
            raise FreeTierError("Model not approved for free serverless training")

        self._key = key
        self._model = base_model
        self._closed = False
        self._samplers: list[FreeRolloutSampler] = []
        self._service = _connect(key)
        try:
            self._training = self._service.create_lora_training_client(
                base_model=base_model, rank=rank, training_tier="free"
            )
            self._session = self._service.training_session_name
            self._run = self._training.run_name
            self.validate_session()
            # Checkpoint paths are "<account>/<run id>/<checkpoint>": bind
            # rollouts to exactly this run.
            self._account_id = self._session.split("/")[1]
            self._run_id = self._run.rsplit("/", 1)[-1]
        except BaseException:
            self.close()
            raise

    def validate_session(self) -> dict:
        """Require a live session and a $0 run, not just a valid account key.

        GetTrainingRun.trainingTier=free is the documented zero-price
        contract, not a measurement of the account's accrued spend. An empty
        tier means paid. A READY session alone can also contain paid runs.
        """
        if self._closed:
            raise FreeTierError("Fireworks session is closed")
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
        session = _read_resource(self._session, self._key)
        if session.get("state") != "READY" or session.get("baseModel") != self._model:
            raise FreeTierError("Fireworks session not active for the requested model")
        run = _read_resource(self._run, self._key)
        if (
            run.get("state") != "READY"
            or run.get("trainingTier") != "free"
            or run.get("sourceTrainingSessionId") != match[2]
            or run.get("baseModel") != self._model
        ):
            raise FreeTierError("No active, zero-cost run bound to this session")
        return {
            "session": {"name": self._session, "state": session.get("state")},
            "run": {
                "name": self._run,
                "state": run.get("state"),
                "trainingTier": run.get("trainingTier"),
            },
        }

    def save_sampler_checkpoint(self, name: str = "rollouts") -> str:
        """Save a sampler snapshot of this free run while it stays active.

        Fireworks prices rollout sampling at $0 only from the active free
        run's own checkpoint: a base model, or a checkpoint whose run has
        ended or expired, bills at paid sampler rates. The returned path is
        the snapshot every free rollout must be bound to. The
        ``save_weights_and_get_sampling_client`` shortcut stays refused: it
        saves and samples in one step, with no validation in between.
        """
        if self._closed:
            raise FreeTierError("Fireworks session is closed")
        # Server-side ids append a suffix to this name, capped at 63 chars
        # overall, leaving 17 for the name a user picks.
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,16}", name):
            raise FreeTierError("Use a checkpoint name of 1-17 safe characters")
        self.validate_session()
        saved = self._training.save_weights_for_sampler(name)
        result = saved.result() if hasattr(saved, "result") else saved
        path = getattr(result, "path", None)
        if not isinstance(path, str) or not path.startswith(f"accounts/{self._account_id}/"):
            raise FreeTierError("Sampler snapshot path missing or foreign")
        self.validate_session()
        return path

    def rollout_sampler(self, checkpoint: str, *, tokenizer=None, cap: int = 10):
        """Open a rollout sampler bound to this active run's own snapshot.

        A checkpoint from another run, or one whose session has expired,
        bills at paid sampler rates, so the path must be this run's own
        ``<account>/<run id>/<checkpoint>``. ``cap`` bounds the requests
        the sampler may send; every one is bracketed by a live free-run
        re-read (see ``FreeRolloutSampler``).
        """
        if self._closed:
            raise FreeTierError("Fireworks session is closed")
        if not isinstance(cap, int) or isinstance(cap, bool) or cap < 1:
            raise FreeTierError("Rollout cap must be a positive request count")
        self.validate_session()
        segments = checkpoint.split("/")
        if (
            len(segments) != 4
            or segments[:2] != ["accounts", self._account_id]
            or segments[2] != self._run_id
        ):
            raise FreeTierError("Checkpoint is not this active free run's own snapshot")
        sampling = self._service.create_sampling_client(
            model_path=checkpoint, tokenizer=tokenizer
        )
        sampler = FreeRolloutSampler(self, sampling, checkpoint, cap=cap)
        self._samplers.append(sampler)
        return sampler

    def forward_backward(self, data, loss_fn, loss_fn_config=None):
        self.validate_session()
        return self._training.forward_backward(data, loss_fn, loss_fn_config)

    def optim_step(self, optim_params):
        self.validate_session()
        return self._training.optim_step(optim_params)

    def sample(self, *args, **kwargs) -> NoReturn:
        # Even a saved free-run checkpoint becomes paid after expiry, and
        # this shortcut dispatches with no per-request validation in
        # between. The verified path is save_sampler_checkpoint() +
        # rollout_sampler(), which bracket every request with a fresh
        # control-plane read of the run.
        raise FreeTierError("Sampling disabled: use save_sampler_checkpoint + rollout_sampler")

    create_sampling_client = sample
    save_weights_and_get_sampling_client = sample

    def __enter__(self) -> FireworksFreeClient:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                for sampler in self._samplers:
                    sampler.close()
            finally:
                self._service.delete_training_session()
                self._service.close()


def _digest_ids(ids: Sequence[int]) -> str:
    """Stable digest of one token list, for receipts that carry no text."""
    payload = json.dumps(list(ids), separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _rollout_tokens(reply) -> tuple[list[int], str]:
    """The first sequence's token ids and stop reason from a Tinker-shaped result.

    Anything else — zero sequences, several, or a body without integer
    token ids — refuses rather than guess: a misread draw must not pass
    for a rollout. The stop reason rides along as receipt evidence, so a
    rollout cut off by the token budget cannot pass for a full answer.
    """
    sequences = getattr(reply, "sequences", None)
    if sequences is None and isinstance(reply, dict):
        sequences = reply.get("sequences")
    if not isinstance(sequences, (list, tuple)) or len(sequences) != 1:
        raise FreeTierError("Expected exactly one sampled sequence per request")
    first = sequences[0]
    tokens = getattr(first, "tokens", None)
    if tokens is None and isinstance(first, dict):
        tokens = first.get("tokens")
    if not isinstance(tokens, (list, tuple)) or not all(
        isinstance(token, int) and not isinstance(token, bool) for token in tokens
    ):
        raise FreeTierError("Sampling result did not carry integer token ids")
    stop = getattr(first, "stop_reason", None)
    if stop is None and isinstance(first, dict):
        stop = first.get("stop_reason")
    return list(tokens), "" if stop is None else str(stop)


class FreeRolloutSampler:
    """One rollout per request, bracketed by live free-run validation.

    A sampler request costs $0 exactly when it samples this run's own
    checkpoint while the control plane reports the run READY with
    ``trainingTier=free``. Before every dispatch this sampler re-reads the
    session and run, and after every reply it re-reads them again; a read
    that fails raises before the draw can be recorded as free.
    ``num_samples=1`` is fixed so one request is exactly one rollout.
    """

    def __init__(self, client: FireworksFreeClient, sampling, checkpoint: str, *, cap: int):
        self._client = client
        self._sampling = sampling
        self._checkpoint = checkpoint
        self._cap = cap
        self._sent = 0
        self.closed = False
        self.draws: list[dict] = []

    def sample(
        self,
        prompt_ids: Sequence[int],
        *,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 1.0,
    ) -> dict:
        if self.closed or self._client._closed:
            raise FreeTierError("Sampler is closed")
        if self._sent >= self._cap:
            raise FreeTierError(f"Rollout cap reached: {self._cap} requests")
        if (
            not isinstance(prompt_ids, (list, tuple))
            or not prompt_ids
            or not all(
                isinstance(token, int) and not isinstance(token, bool) and 0 <= token < 2**31
                for token in prompt_ids
            )
        ):
            raise FreeTierError("prompt_ids must be nonempty integer token ids")
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
            raise FreeTierError("max_tokens must be a positive token count")
        # Lazy import: local training and tests do not need the SDK.
        from fireworks.training.sdk import types

        pre = self._client.validate_session()
        reply = self._sampling.sample(
            prompt=types.ModelInput.from_ints(list(prompt_ids)),
            num_samples=1,
            sampling_params=types.SamplingParams(
                max_tokens=max_tokens, temperature=temperature, top_p=top_p
            ),
        )
        tokens, stop_reason = _rollout_tokens(
            reply.result() if hasattr(reply, "result") else reply
        )
        post = self._client.validate_session()
        self._sent += 1
        draw = {
            "index": self._sent - 1,
            "checkpoint": self._checkpoint,
            "prompt_tokens": len(prompt_ids),
            "tokens": tokens,
            "rollout_tokens": len(tokens),
            "stop_reason": stop_reason,
            "tokens_digest": _digest_ids(tokens),
            "sampling_params": {
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
            },
            "pre": pre,
            "post": post,
        }
        self.draws.append(draw)
        return draw

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        close = getattr(self._sampling, "close", None)
        if callable(close):
            close()
