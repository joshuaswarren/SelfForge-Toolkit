"""G21's bounded, training-only Inkling 2 Small preset, shared with the G43 dry run."""

from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from pathlib import Path
import tomllib

from . import fireworks_free as fw

CONFIG = Path(__file__).resolve().parents[1] / "configs/fireworks-594b-lora.toml"
MODEL = "accounts/fireworks/models/inkling-2-small"
# Use the documented *inactive* session expiry as a conservative local ceiling
# even while active. Fireworks has no free-tier token cap or guaranteed speed.
SESSION_SECONDS = 10 * 60


@dataclass(frozen=True)
class TrainingConfig:
    base_model: str
    training_tier: str
    sampling: bool
    lora_rank: int
    lora_alpha: int
    max_tokens: int
    tokens_per_step: int
    step_timeout_seconds: int

    def __post_init__(self):
        if self.base_model != MODEL or self.training_tier != "free" or self.sampling is not False:
            raise fw.FreeTierError("G21 requires training-only free Inkling 2 Small")
        limits = (
            self.lora_rank, self.lora_alpha, self.max_tokens,
            self.tokens_per_step, self.step_timeout_seconds,
        )
        if any(type(n) is not int or n <= 0 for n in limits):
            raise fw.FreeTierError("G21 LoRA and budget values must be positive integers")
        # Pin the local rank/scale and batch envelope, not a provider-wide rank limit.
        if (self.lora_rank, self.lora_alpha) != (16, 32) or self.tokens_per_step > 4096:
            raise fw.FreeTierError("Outside the G21 LoRA step profile")
        if self.max_steps * self.step_timeout_seconds >= SESSION_SECONDS:
            raise fw.FreeTierError("G21 token budget exceeds the training window")

    @property
    def max_steps(self) -> int:
        # A partial final batch still needs a whole step slot.
        return (self.max_tokens + self.tokens_per_step - 1) // self.tokens_per_step

    def plan(self, today: date | None = None, dataset: dict | None = None) -> dict:
        request = fw.plan_free_training_request(
            self.base_model, rank=self.lora_rank, alpha=self.lora_alpha, today=today, dataset=dataset
        )
        # These are local limits, not SDK factory or sampler arguments.
        request["budget"] = {
            "max_tokens": self.max_tokens,
            "tokens_per_step": self.tokens_per_step,
            "max_steps": self.max_steps,
            "step_timeout_seconds": self.step_timeout_seconds,
            "sampling": self.sampling,
        }
        return request

    def train(self, batches: list, optim_params) -> list:
        """Return the SFT step outputs from one free session. Never retry or sample."""
        if not 1 <= len(batches) <= self.max_steps:
            raise fw.FreeTierError("Outside the G21 step budget")
        batches = [list(batch) for batch in batches]
        total = 0
        for batch in batches:
            lengths = [datum.model_input.length for datum in batch]
            if not lengths or any(type(n) is not int or n <= 0 for n in lengths):
                raise fw.FreeTierError("Missing or invalid training token count")
            tokens = sum(lengths)
            total += tokens
            if tokens > self.tokens_per_step or total > self.max_tokens:
                raise fw.FreeTierError("Outside the G21 token budget")

        # Bound client waits, not remote throughput. Include setup in the
        # session clock and both control-plane checks in each step slot.
        cutoff = datetime.combine(fw.FIREWORKS_FREE_PROMO_END, time.min, UTC)
        start = fw.monotonic()
        window = min(SESSION_SECONDS, (cutoff - fw.datetime.now(UTC)).total_seconds())
        if len(batches) * self.step_timeout_seconds >= window:
            raise fw.FreeTierError("Not enough time before promo expiry")
        outputs = []
        with fw.FireworksFreeClient(
            self.base_model, rank=self.lora_rank, alpha=self.lora_alpha
        ) as client:
            for batch in batches:
                deadline = fw.monotonic() + self.step_timeout_seconds
                if deadline >= start + window:
                    raise fw.FreeTierError("No time for another G21 step")
                forward = client.forward_backward(batch, "cross_entropy", deadline=deadline)
                outputs.append(forward.result(timeout=fw.remaining_seconds(deadline)))
                update = client.optim_step(optim_params, deadline=deadline)
                update.result(timeout=fw.remaining_seconds(deadline))
                fw.remaining_seconds(deadline)
        return outputs


def load_config() -> TrainingConfig:
    with CONFIG.open("rb") as config:
        return TrainingConfig(**tomllib.load(config))
