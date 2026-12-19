"""Evidence for Ali Ghodsi's four Strong-RSI conditions (All-In, 46:22-48:22).

https://www.youtube.com/watch?v=1bR0gtecoHU&t=2782s

SelfForge uses increasing gains in inverse training time, falling total training
FLOPs and positive, non-shrinking gains on every frozen held-out domain. A loop
also needs two or more consecutive, attributed self-improvements. This tests
an observed window, not whether the trend can continue indefinitely.
"""
from fractions import Fraction
from itertools import pairwise
from operator import ge, gt


def _number(value, field: str) -> Fraction:
    if type(value) not in (float, int):
        raise ValueError(f"{field} must be numeric")
    # Compare decimal measurements exactly: 0.4 - 0.3 and 0.5 - 0.4 are equal gains.
    return Fraction(str(value))


def _name(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _measurements(row: dict):
    if not isinstance(row, dict) or row.get("ok", True) is not True:
        raise ValueError("expected a completed generation record")
    if type(row.get("generation")) is not int or row["generation"] < 1:
        raise ValueError("generation must be a positive integer")
    seconds = _number(row.get("train_seconds"), "train_seconds")
    flops = _number(row.get("train_flops"), "train_flops")
    if seconds <= 0 or flops <= 0:
        raise ValueError("train_seconds and train_flops must be positive")
    acc = row.get("heldout_accuracy")
    if not _name(row.get("eval_suite")) or not isinstance(acc, dict) or len(acc) < 2:
        raise ValueError("need a named eval_suite and at least two held-out domains")
    scores = {key: _number(value, "heldout_accuracy") for key, value in acc.items()}
    if any(not _name(key) or not 0 <= value <= 1 for key, value in scores.items()):
        raise ValueError("heldout_accuracy needs named domains with scores in [0, 1]")
    return 1 / seconds, flops, scores


def _improves(values, *, accelerate: bool) -> bool:
    gains = [b - a for a, b in pairwise(values)]
    compare = gt if accelerate else ge
    return min(gains) > 0 and all(compare(current, previous) for previous, current in pairwise(gains))


def _linked(history) -> bool:
    artifacts = set()
    for previous, current in pairwise(history):
        source = current.get("improved_by")
        artifact = current.get("loop_artifact")
        if type(source) is not int or source != previous["generation"]:
            return False
        if not _name(artifact) or artifact.strip() in artifacts:
            return False
        artifacts.add(artifact.strip())
    return True


def scorecard(history: object = ()) -> dict:
    """Score completed generations in order. None means insufficient measurements."""
    if not isinstance(history, (list, tuple)):
        raise ValueError("expected an array of generation records")
    data = [_measurements(row) for row in history]
    for previous, current in pairwise(history):
        if current["generation"] != previous["generation"] + 1:
            raise ValueError("generations must be consecutive and in order")
        if (current["eval_suite"] != previous["eval_suite"]
                or current["heldout_accuracy"].keys() != previous["heldout_accuracy"].keys()):
            raise ValueError("eval_suite and held-out domains must stay fixed")

    factors: dict[str, bool | None] = dict.fromkeys(
        ("faster_training", "fewer_resources", "broad_accuracy", "repeatable_loop")
    )
    if len(data) >= 2:
        speeds, resources, scores = zip(*data)
        factors["fewer_resources"] = all(b < a for a, b in pairwise(resources))
        factors["broad_accuracy"] = all(
            _improves((row[key] for row in scores), accelerate=False) for key in scores[0]
        )
        if len(data) >= 3:
            factors["faster_training"] = _improves(speeds, accelerate=True)
            factors["repeatable_loop"] = (
                factors["faster_training"] and factors["fewer_resources"] and factors["broad_accuracy"]
                and _linked(history)
            )
    return {
        "schema": "strong-rsi/1",
        "generations": [row["generation"] for row in history],
        "factors": factors,
        "score": sum(result is True for result in factors.values()),
        "ok": all(factors.values()),
    }
