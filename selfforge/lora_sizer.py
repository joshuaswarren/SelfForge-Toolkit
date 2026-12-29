"""Size LoRA adapters using supervised-token code length and capacity curves."""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, TypeVar

LN2 = math.log(2)
IGNORE_INDEX = -100
DEFAULT_TARGET = 0.95
DEFAULT_WEIGHT_BITS = 16


@dataclass(frozen=True)
class DatasetInformation:
    bits: float
    supervised_tokens: int

    @property
    def bits_per_token(self) -> float:
        return self.bits / self.supervised_tokens


def _number(value: Any, name: str, *, minimum: float = 0.0) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite number >= {minimum:g}")
    try:
        value = float(value)
    except OverflowError:
        value = math.inf
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be a finite number >= {minimum:g}")
    return value


def _integer(value: Any, name: str, *, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


T = TypeVar("T")


def _read_jsonl(path: str | Path, decode: Callable[[dict], T]) -> Iterator[T]:
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                yield decode(row)
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc


def _summarize(rows: Iterable[tuple[int, float]], unit: str) -> DatasetInformation:
    count = 0

    def totals() -> Iterator[float]:
        nonlocal count
        for tokens, nll in rows:
            count += tokens
            yield nll

    total = math.fsum(totals())
    if not count:
        raise ValueError("input contains no supervised tokens")
    bits = _number(total if unit == "bits" else total / LN2, "dataset bits")
    return DatasetInformation(bits, count)


def _offline_row(row: dict) -> tuple[int, float]:
    fields = {"nlls", "nll", "loss"} & row.keys()
    if len(fields) != 1:
        raise ValueError("provide exactly one of nlls (per token), nll (sum), or loss (mean)")
    field = fields.pop()
    if field == "nlls":
        losses = row[field]
        if not isinstance(losses, list) or not losses:
            raise ValueError("nlls must be a non-empty list of supervised-token losses")
        if "num_tokens" in row and _integer(row["num_tokens"], "num_tokens") != len(losses):
            raise ValueError("num_tokens does not match the length of nlls")
        return len(losses), math.fsum(_number(value, "nlls entry") for value in losses)
    count = _integer(row.get("num_tokens"), "num_tokens")
    nll = _number(row[field], field)
    return count, _number(nll * count, "total row NLL") if field == "loss" else nll


def score_offline_jsonl(path: str | Path, *, unit: str = "nats") -> DatasetInformation:
    """Sum supervised-token NLLs, or count-weighted mean losses, in JSONL."""
    if unit not in {"nats", "bits"}:
        raise ValueError("loss unit must be nats or bits")
    return _summarize(_read_jsonl(path, _offline_row), unit)


def _token_ids(values: Any) -> list[int]:
    if not isinstance(values, list) or not values:
        raise ValueError("input_ids must be a non-empty list")
    return [_integer(value, "token ID", minimum=0) for value in values]


def _supervised_tokens(row: dict, tokenizer: Any) -> tuple[list[int], list[int]]:
    """Return input IDs and the token (not logit) positions to score."""
    if "input_ids" in row or "labels" in row:
        if {"messages", "prompt", "response", "target", "chosen"} & row.keys():
            raise ValueError("provide either input_ids/labels or text, not both")
        if "attention_mask" in row:
            # Do not silently treat masked/padded tokens as context.
            raise ValueError("pretokenized rows must be unpadded; omit attention_mask")
        ids = _token_ids(row.get("input_ids"))
        labels = row.get("labels")
        if not isinstance(labels, list) or len(labels) != len(ids):
            raise ValueError("labels must be a list aligned with input_ids")
        if any(type(label) is not int or label not in (IGNORE_INDEX, token)
               for token, label in zip(ids, labels)):
            raise ValueError("labels must equal input_ids at supervised positions, or be -100")
        positions = [i for i, label in enumerate(labels) if label != IGNORE_INDEX]
    else:
        if "messages" in row:
            if {"prompt", "response", "target"} & row.keys():
                raise ValueError("provide either messages or prompt/response text, not both")
            messages = row["messages"]
            chosen = row.get("chosen", [])
            if not isinstance(messages, list) or not isinstance(chosen, list):
                raise ValueError("messages and chosen must be lists of chat turns")
            messages = messages + chosen
        elif (isinstance(row.get("prompt"), str) and "chosen" not in row
              and len({"response", "target"} & row.keys()) == 1):
            messages = [{"role": "user", "content": row["prompt"]},
                        {"role": "assistant", "content": row.get("response", row.get("target"))}]
        else:
            raise ValueError("expected messages, prompt and response/target, or input_ids and labels")
        if any(not isinstance(turn, dict) or not isinstance(turn.get("role"), str)
               or not isinstance(turn.get("content"), str) for turn in messages):
            raise ValueError("each chat turn needs a string role and content")
        if not any(turn["role"] == "assistant" for turn in messages):
            raise ValueError("chat row has no assistant turn")
        if tokenizer is None or not tokenizer.chat_template:
            raise ValueError("text rows require a chat template with an assistant mask; use input_ids/labels instead")
        encoded = tokenizer.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_assistant_tokens_mask=True,
            add_generation_prompt=False, truncation=False, padding=False,
        )
        ids = _token_ids(encoded.get("input_ids"))
        mask = encoded.get("assistant_masks")
        if not isinstance(mask, list) or len(mask) != len(ids) or any(bit not in (0, 1) for bit in mask):
            raise ValueError("chat template did not return an aligned assistant mask; use input_ids/labels")
        positions = [i for i, bit in enumerate(mask) if bit]
    if not positions:
        raise ValueError("no supervised tokens; for chat rows check the template's {% generation %} spans")
    if positions[0] == 0:
        raise ValueError("the first token cannot be supervised without preceding context (e.g. BOS)")
    return ids, positions


def score_live_jsonl(
    path: str | Path, model: Any, tokenizer: Any = None, *, max_length: int | None = None,
    load_tokenizer: Callable[[], Any] | None = None,
) -> DatasetInformation:
    """Teacher-force a torch causal LM on unpadded inputs; sum only supervised NLLs.

    The model must already be on a single device. Nothing is silently truncated.
    """
    import torch
    import torch.nn.functional as functional

    config = getattr(model, "config", None)
    if hasattr(config, "get_text_config"):
        config = config.get_text_config()
    context = getattr(config, "max_position_embeddings", None)
    if max_length is not None:
        max_length = _integer(max_length, "max_length")
    if type(context) is int and context > 0:
        max_length = context if max_length is None else min(max_length, context)
    embeddings = model.get_input_embeddings()
    device = embeddings.weight.device

    def score(row: dict) -> tuple[int, float]:
        nonlocal tokenizer
        if tokenizer is None and load_tokenizer is not None and not {"input_ids", "labels"} & row.keys():
            tokenizer = load_tokenizer()
        ids, positions = _supervised_tokens(row, tokenizer)
        if max_length is not None and len(ids) > max_length:
            raise ValueError(f"row has {len(ids)} tokens, above the {max_length}-token limit; no truncation applied")
        if max(ids) >= embeddings.weight.shape[0]:
            raise ValueError("token ID is outside the model's input vocabulary")
        tokens = torch.tensor([ids], device=device, dtype=torch.long)
        logits = model(input_ids=tokens, use_cache=False).logits[0]
        indices = torch.tensor(positions, device=device, dtype=torch.long)
        # Bound the extra full-precision allocation even for long answers.
        sums = []
        for chunk in indices.split(128):
            targets = tokens[0, chunk]
            # MPS does not support float64; still accumulate token losses on CPU in float64.
            dtype = torch.float32 if device.type == "mps" else torch.float64
            nlls = functional.cross_entropy(logits[chunk - 1].to(dtype), targets, reduction="none")
            sums.append(nlls.to(device="cpu", dtype=torch.float64).sum().item())
        return len(positions), _number(math.fsum(sums), "supervised NLL")

    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            return _summarize(_read_jsonl(path, score), "nats")
    finally:
        if was_training:
            model.train()


def _mp_capacity(m: int, n: int, rank: int) -> float:
    """Integrate the upper rank/m fraction of the Marchenko–Pastur spectrum."""
    full = m * n / (2 * LN2)
    if rank in (0, m):
        return full if rank else 0.0
    gamma = m / n
    q = math.sqrt(gamma)
    fraction = rank / m
    lo, hi = 0.0, math.pi
    # Angle parameterization avoids quadrature across the square-case singularity.
    for _ in range(52):
        phi = (lo + hi) / 2
        mass = ((1 + gamma) * phi - 2 * q * math.sin(phi)
                - 2 * (1 - gamma) * math.atan((1 - q) / (1 + q) * math.tan(phi / 2)))
        if mass < fraction * (2 * math.pi * gamma):
            lo = phi
        else:
            hi = phi
    phi = (lo + hi) / 2
    return full * (phi - math.sin(phi) * math.cos(phi)) / math.pi


def fisher_wilks_curve(
    rows: int, columns: int, *, max_rank: int | None = None,
    samples: int = 0, seed: int = 0,
) -> tuple[float, ...]:
    """Estimate C(r) in bits for ranks 0..max_rank of a single matrix.

    The default uses the large-matrix Marchenko–Pastur approximation. Positive
    samples use seeded Gaussian SVDs to approximate the finite-matrix expectation.
    Both use the exact full-rank expectation mn/(2 ln 2).
    """
    m, n = sorted((_integer(rows, "rows"), _integer(columns, "columns")))
    limit = m if max_rank is None else _integer(max_rank, "max_rank", minimum=0)
    if limit > m:
        raise ValueError("max_rank exceeds the smaller matrix dimension")
    samples = _integer(samples, "samples", minimum=0)
    seed = _integer(seed, "seed", minimum=0)
    if not samples or limit == 0 or m == 1:
        return tuple(_mp_capacity(m, n, rank) for rank in range(limit + 1))

    import numpy as np

    rng = np.random.default_rng(seed)
    cumulative = np.zeros(limit)
    for _ in range(samples):
        energy = np.linalg.svd(rng.standard_normal((m, n)), compute_uv=False) ** 2
        # The Gaussian radius is independent of direction. Averaging energy
        # fractions and restoring the exact mean energy reduces sampling noise.
        cumulative += np.cumsum(energy[:limit]) / energy.sum()
    full = m * n / (2 * LN2)
    curve = (0.0, *(cumulative * (full / samples)).tolist())
    return (*curve[:-1], full) if limit == m else curve


@dataclass(frozen=True)
class LogLogisticFit:
    bits_inf: float
    tau: float
    c: float
    rmse_bits: float
    last_step: int
    fraction_at_last_step: float
    warnings: tuple[str, ...]

    def bits_at(self, steps: int) -> float:
        """Evaluate the fitted curve without raising powers of training steps."""
        steps = _integer(steps, "steps", minimum=0)
        if steps == 0:
            return 0.0
        z = self.c * (math.log(steps) - math.log(self.tau))
        exp = math.exp(-abs(z))
        return self.bits_inf * (1.0 if z >= 0 else exp) / (1 + exp)


def fit_log_logistic(observations: Iterable[tuple[int, float]]) -> LogLogisticFit:
    """Fit bits(T) = bits_inf * sigmoid(c * (log(T) - log(tau)))."""
    series = sorted((_integer(step, "steps"), _number(bits, "stored bits"))
                    for step, bits in observations)
    if len(series) < 4 or len({step for step, _ in series}) != len(series):
        raise ValueError("each rank needs at least four distinct positive training steps (no duplicates)")
    if len({bits for _, bits in series}) < 3 or series[-1][1] <= series[0][1]:
        raise ValueError("stored bits must show a measurable rise across training to fit an asymptote")

    try:
        import numpy as np
        from scipy.optimize import least_squares
        from scipy.special import expit
    except ImportError as exc:
        raise ValueError("empirical capacity fitting requires NumPy and SciPy") from exc

    steps, bits = zip(*series)
    scale = max(bits)
    x = np.array([math.log(step) for step in steps])
    y = np.array(bits) / scale
    # Bound extrapolation in log space, and surface fits that hit those bounds.
    lower = np.array([-14.0, x[0] - 14, math.log(0.001)])
    upper = np.array([14.0, x[-1] + 14, math.log(50)])

    def residual(params):
        log_amplitude, log_tau, log_c = params
        return np.exp(log_amplitude) * expit(np.exp(log_c) * (x - log_tau)) - y

    fits = [least_squares(residual, (math.log(amplitude), center, math.log(slope)),
                          bounds=(lower, upper), max_nfev=1000)
            for amplitude in (1.05, 2.0)
            for center in (float(np.median(x)), x[-1])
            for slope in (0.5, 2.0)]
    converged = [fit for fit in fits if fit.success]
    if not converged:
        raise ValueError("asymptote fit did not converge; collect longer or cleaner runs")
    fit = min(converged, key=lambda fit: fit.cost)
    log_amplitude, log_tau, log_c = fit.x.tolist()
    c = math.exp(log_c)
    last_fraction = float(expit(c * (x[-1] - log_tau)))
    warnings = []
    if last_fraction < 0.8:
        warnings.append("Last checkpoint is below 80% of the fitted asymptote; extrapolation is uncertain.")
    if np.any(fit.active_mask) or np.min(np.minimum(fit.x - lower, upper - fit.x)) < 0.01:
        warnings.append("Fit is near a parameter bound; collect longer or better-spaced runs.")
    return LogLogisticFit(
        _number(scale * math.exp(log_amplitude), "fitted asymptote"), math.exp(log_tau), c,
        scale * math.sqrt(2 * fit.cost / len(series)), steps[-1], last_fraction, tuple(warnings),
    )


def read_calibration_jsonl(path: str | Path) -> dict[int, list[tuple[int, float]]]:
    """Read joint training observations grouped by rank."""
    def decode(row: dict) -> tuple[int, int, float]:
        return (_integer(row.get("rank"), "rank"), _integer(row.get("steps"), "steps"),
                _number(row.get("bits"), "stored bits"))

    runs = defaultdict(list)
    for rank, steps, bits in _read_jsonl(path, decode):
        runs[rank].append((steps, bits))
    if not runs:
        raise ValueError("calibration has no observations")
    return dict(runs)


@dataclass(frozen=True)
class CapacityPoint:
    rank: int
    capacity_bits: float
    additive_bits: float
    fit: LogLogisticFit | None = None

    @property
    def joint_to_additive_ratio(self) -> float | None:
        return self.capacity_bits / self.additive_bits if self.fit and self.additive_bits else None


def capacity_curve(
    matrices: Iterable[tuple[int, int]], *, max_rank: int | None = None,
    calibration: dict[int, list[tuple[int, float]]] | None = None,
    samples: int = 0, seed: int = 0,
) -> tuple[CapacityPoint, ...]:
    """Build a uniform-rank curve; measured joint fits take priority over theory.

    The sum of isolated predictions is only a reference for multiple matrices.
    Joint capacity is reported at measured ranks, with no extrapolation in rank.
    """
    shapes = Counter(tuple(sorted((_integer(m, "rows"), _integer(n, "columns")))) for m, n in matrices)
    if not shapes:
        raise ValueError("provide at least one target matrix")
    dimension_limit = min(m for m, _ in shapes)
    limit = dimension_limit if max_rank is None else _integer(max_rank, "max_rank")
    if limit > dimension_limit:
        raise ValueError("max_rank exceeds the smaller dimension of a target matrix")
    fits = {}
    if calibration is not None:
        if not calibration:
            raise ValueError("calibration has no observations")
        for rank in calibration:
            if _integer(rank, "rank") > dimension_limit:
                raise ValueError(f"calibration rank {rank} exceeds a target matrix dimension")
        for rank, points in sorted(calibration.items()):
            if rank <= limit:
                try:
                    fits[rank] = fit_log_logistic(points)
                except ValueError as exc:
                    raise ValueError(f"calibration rank {rank}: {exc}") from exc
        if not fits:
            raise ValueError("calibration has no rank at or below max_rank")
    elif sum(shapes.values()) != 1:
        raise ValueError("multiple target matrices require joint calibration; summed theory is not joint capacity")

    ranks = [0, *fits] if calibration is not None else range(limit + 1)
    reference = [(count, fisher_wilks_curve(m, n, max_rank=ranks[-1], samples=samples, seed=seed))
                 for (m, n), count in shapes.items()]
    curve = []
    for rank in ranks:
        additive = math.fsum(count * values[rank] for count, values in reference)
        fit = fits.get(rank)
        curve.append(CapacityPoint(rank, fit.bits_inf if fit else additive, additive, fit))
    return tuple(curve)


@dataclass(frozen=True)
class RankRecommendation:
    recommended_rank: int | None
    target_bits: float
    assessed_rank: int
    assessed_capacity_bits: float
    status: str
    warnings: tuple[str, ...]


def _validate_target(dataset_bits: float, target: float, overcapacity_ratio: float) -> None:
    _number(dataset_bits, "dataset bits")
    if not 0 < _number(target, "target fraction") <= 1:
        raise ValueError("target fraction must be in (0, 1]")
    _number(overcapacity_ratio, "overcapacity ratio", minimum=1)


def _assess_rank(
    rank: int, capacity: float | Fraction, recommended: int | None, target_bits: float | Fraction,
    dataset_bits: float | Fraction, overcapacity_ratio: float | Fraction,
) -> tuple[str, tuple[str, ...]]:
    if capacity < target_bits:
        return "under_capacity", (f"Under-capacity: rank {rank} falls short of the target by "
                                  f"{float(target_bits - capacity):.6g} bits.",)
    if capacity > 0 and (dataset_bits == 0 or capacity / dataset_bits >= overcapacity_ratio):
        return "over_capacity", (f"Rank {rank} has excess capacity relative to the entire dataset; "
                                 "it may be over-parameterized. Check held-out loss for overfitting.",)
    if recommended is not None and rank > recommended:
        return "meets_target", (f"Rank {rank} is larger than necessary for the target; "
                                f"try rank {recommended} and compare held-out loss.",)
    return "meets_target", ()


def recommend_rank(
    dataset_bits: float, curve: Iterable[CapacityPoint], *, target: float = DEFAULT_TARGET,
    check_rank: int | None = None, overcapacity_ratio: float = 2.0,
) -> RankRecommendation:
    """Find the smallest supported rank meeting the target, and assess a rank."""
    _validate_target(dataset_bits, target, overcapacity_ratio)
    points = {}
    for point in curve:
        rank = _integer(point.rank, "rank", minimum=0)
        bits = _number(point.capacity_bits, "capacity bits")
        if rank in points or (rank == 0 and bits != 0):
            raise ValueError("capacity curve must have unique ranks and zero capacity at rank zero")
        points[rank] = point
    points.setdefault(0, CapacityPoint(0, 0.0, 0.0))
    ranked = sorted(points.values(), key=lambda point: point.rank)
    target_bits = dataset_bits * target
    chosen = next((point for point in ranked if point.capacity_bits >= target_bits), None)
    warnings = []
    if any(a.capacity_bits > b.capacity_bits for a, b in zip(ranked, ranked[1:])):
        warnings.append("Capacity decreases at some ranks; inspect calibration noise or rank-dependent training settings.")
    if chosen is None:
        warnings.append("Under-capacity: no evaluated rank meets the target; extend the rank range or calibrate a broader adapter scope.")
    else:
        lower = [point for point in ranked if point.rank < chosen.rank]
        if len(lower) < chosen.rank:
            warnings.append("Some smaller ranks were not calibrated; this is the smallest qualifying evaluated rank only.")
    if check_rank is not None:
        check_rank = _integer(check_rank, "check_rank", minimum=0)
        if check_rank not in points:
            raise ValueError(f"rank {check_rank} was not evaluated; use a rank in the capacity curve")
        assessed = points[check_rank]
    else:
        assessed = chosen or max(ranked, key=lambda point: point.capacity_bits)
    recommended = chosen.rank if chosen else None
    status, assessment = _assess_rank(assessed.rank, assessed.capacity_bits, recommended, target_bits,
                                      dataset_bits, overcapacity_ratio)
    warnings.extend(assessment)
    for point in ranked:
        if point.fit:
            warnings.extend(f"Rank {point.rank}: {warning}" for warning in point.fit.warnings)
    return RankRecommendation(recommended, target_bits, assessed.rank, assessed.capacity_bits, status, tuple(warnings))


@dataclass(frozen=True)
class TargetModule:
    """A group of identical, independently adapted linear maps."""

    name: str
    rows: int
    columns: int
    count: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or any(c.isspace() for c in self.name):
            raise ValueError("target module name must be nonempty and contain no whitespace")
        _integer(self.rows, "rows")
        _integer(self.columns, "columns")
        _integer(self.count, "count")

    @property
    def parameters_per_rank(self) -> int:
        return self.count * (self.rows + self.columns)


@dataclass(frozen=True)
class LayoutBudget:
    target_modules: tuple[TargetModule, ...]
    rank: int
    trainable_parameters: int
    parameter_bits: int
    capacity_bits: float


@dataclass(frozen=True)
class LayoutPlan:
    target_bits: float
    minimum_parameters: int
    minimum_parameter_bits: int
    recommended_layout: LayoutBudget | None
    assessed_layout: LayoutBudget
    status: str
    warnings: tuple[str, ...]


def recommend_layout(
    dataset_bits: float, layouts: Iterable[Iterable[TargetModule]], *, capacity_bits_per_param: float,
    weight_bits: int = DEFAULT_WEIGHT_BITS, target: float = DEFAULT_TARGET, max_rank: int | None = None,
    check_rank: int | None = None, overcapacity_ratio: float = 2.0,
) -> LayoutPlan:
    """Minimize A+B payload over alternative scopes under an explicit linear capacity assumption.

    Each scope uses a uniform rank. Prefer lower rank on equal cost, then input
    order. If none fits, assess the highest available capacity instead.
    """
    _validate_target(dataset_bits, target, overcapacity_ratio)
    _integer(weight_bits, "weight_bits")
    if max_rank is not None:
        _integer(max_rank, "max_rank")
    if not _number(capacity_bits_per_param, "capacity_bits_per_param"):
        raise ValueError("capacity_bits_per_param must be positive")

    # Decimal inputs at a rank boundary must not round up to an extra rank.
    code_length = Fraction(str(dataset_bits))
    target_bits = code_length * Fraction(str(target))
    rate = Fraction(str(capacity_bits_per_param))
    minimum = math.ceil(target_bits / rate)

    def budget(modules: tuple[TargetModule, ...], rank: int, per_rank: int) -> LayoutBudget:
        params = rank * per_rank
        return LayoutBudget(modules, rank, params, params * weight_bits, float(params * rate))

    def candidates() -> Iterator[LayoutBudget]:
        for layout in layouts:
            modules = tuple(layout)
            if not modules:
                raise ValueError("a layout must contain at least one target module")
            if len({m.name for m in modules}) != len(modules):
                raise ValueError("duplicate target module name within a layout")
            limit = min(min(m.rows, m.columns) for m in modules)
            if max_rank is not None:
                limit = min(limit, max_rank)
            per_rank = sum(m.parameters_per_rank for m in modules)
            rank = min(limit, (minimum + per_rank - 1) // per_rank)
            yield budget(modules, rank, per_rank)

    def priority(candidate: LayoutBudget) -> tuple[bool, int, int]:
        params = candidate.trainable_parameters
        short = params < minimum
        return short, -params if short else params, candidate.rank

    best = min(candidates(), key=priority, default=None)
    if best is None:
        raise ValueError("provide at least one layout")
    chosen = best if best.trainable_parameters >= minimum else None
    assessed = best
    if check_rank is not None:
        _integer(check_rank, "check_rank", minimum=0)
        if ((max_rank is not None and check_rank > max_rank)
                or any(check_rank > min(m.rows, m.columns) for m in best.target_modules)):
            raise ValueError("check_rank exceeds the rank limit of the selected layout")
        assessed = budget(best.target_modules, check_rank, sum(m.parameters_per_rank for m in best.target_modules))
    status, warnings = _assess_rank(assessed.rank, assessed.trainable_parameters * rate,
                                    chosen.rank if chosen else None, target_bits, code_length,
                                    Fraction(str(overcapacity_ratio)))
    return LayoutPlan(float(target_bits), minimum, minimum * weight_bits, chosen, assessed, status, warnings)
