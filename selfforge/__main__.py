"""SelfForge command-line entry point."""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict
from itertools import repeat

from selfforge import lora_sizer


def _matrix(value: str) -> tuple[int, int, int]:
    match = re.fullmatch(r"([1-9]\d*)[xX]([1-9]\d*)(?::([1-9]\d*))?", value)
    if not match:
        raise argparse.ArgumentTypeError("expected ROWSxCOLS[:COUNT] with positive integers")
    rows, columns, count = match.groups()
    return int(rows), int(columns), int(count or 1)


def _layout(value: str) -> tuple[lora_sizer.TargetModule, ...]:
    modules = []
    for spec in value.split(","):
        name, sep, shape = spec.partition("=")
        if not name or not sep:
            raise argparse.ArgumentTypeError("expected NAME=ROWSxCOLS[:COUNT] per target module")
        modules.append(lora_sizer.TargetModule(name, *_matrix(shape)))
    return tuple(modules)


def _size_lora(args: argparse.Namespace) -> dict:
    if args.offline is not None and any(value is not None for value in (
        args.model, args.revision, args.device, args.max_length,
    )):
        raise ValueError("--model, --revision, --device, and --max-length require --dataset")
    if args.dataset is not None and (not args.model or args.loss_unit is not None):
        raise ValueError("--dataset requires --model and does not accept --loss-unit")

    if args.weight_bits < 1:
        raise ValueError("weight_bits must be positive")
    if args.layout:
        if args.capacity_bits_per_param is None:
            raise ValueError("--layout requires --capacity-bits-per-param")
        if args.calibration or args.mc_samples or args.seed:
            raise ValueError("--calibration, --mc-samples and --seed require --matrix")
    else:
        if args.capacity_bits_per_param is not None:
            raise ValueError("--capacity-bits-per-param requires --layout")
        calibration = lora_sizer.read_calibration_jsonl(args.calibration) if args.calibration else None
        matrices = (shape for m, n, count in args.matrix for shape in repeat((m, n), count))
        curve = lora_sizer.capacity_curve(matrices, max_rank=args.max_rank, calibration=calibration,
                                          samples=args.mc_samples, seed=args.seed)
    if args.offline is not None:
        info = lora_sizer.score_offline_jsonl(args.offline, unit=args.loss_unit or "nats")
    else:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch
        except ImportError as exc:
            raise ValueError("live scoring requires torch and transformers") from exc
        device = torch.device(args.device or "cpu")
        model = AutoModelForCausalLM.from_pretrained(
            args.model, revision=args.revision, dtype="auto", trust_remote_code=False,
        ).to(device)
        info = lora_sizer.score_live_jsonl(
            args.dataset, model, max_length=args.max_length,
            load_tokenizer=lambda: AutoTokenizer.from_pretrained(
                args.model, revision=args.revision, trust_remote_code=False,
            ),
        )

    report = {
        "dataset": {**asdict(info), "bits_per_token": info.bits_per_token},
        "target_fraction": args.target,
        "weight_bits": args.weight_bits,
    }
    if args.layout:
        plan = lora_sizer.recommend_layout(
            info.bits, args.layout, capacity_bits_per_param=args.capacity_bits_per_param, weight_bits=args.weight_bits,
            max_rank=args.max_rank, target=args.target, check_rank=args.check_rank,
            overcapacity_ratio=args.overcapacity_ratio,
        )
        return {
            **report, **asdict(plan),
            "capacity_method": "linear_estimate",
            "capacity_bits_per_param": args.capacity_bits_per_param,
            "recommended_rank": plan.recommended_layout.rank if plan.recommended_layout else None,
            "assessed_rank": plan.assessed_layout.rank,
            "assessed_capacity_bits": plan.assessed_layout.capacity_bits,
        }

    per_rank = sum((m + n) * count for m, n, count in args.matrix)
    result = lora_sizer.recommend_rank(info.bits, curve, target=args.target, check_rank=args.check_rank,
                                       overcapacity_ratio=args.overcapacity_ratio)
    return {
        **report,
        "capacity_method": ("joint_empirical" if calibration is not None else
                            "fisher_wilks_monte_carlo" if args.mc_samples else "fisher_wilks_marchenko_pastur"),
        "capacity_curve": [{**asdict(point), "joint_to_additive_ratio": point.joint_to_additive_ratio,
                            "trainable_parameters": point.rank * per_rank,
                            "parameter_bits": point.rank * per_rank * args.weight_bits}
                           for point in curve],
        **asdict(result),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m selfforge")
    commands = parser.add_subparsers(dest="command", required=True)
    size = commands.add_parser("size-lora", help="size LoRA ranks from supervised dataset information")
    source = size.add_mutually_exclusive_group(required=True)
    source.add_argument("--offline", help="JSONL of supervised-token NLLs or mean losses")
    source.add_argument("--dataset", help="live-scoring JSONL of chat or pretokenized input/label rows")
    size.add_argument("--loss-unit", choices=("nats", "bits"), help="offline loss unit (default: nats)")
    size.add_argument("--model", help="base model ID or local path for live scoring")
    size.add_argument("--revision", help="Hugging Face revision for model and tokenizer")
    size.add_argument("--device", help="single torch device for live scoring (default: cpu)")
    size.add_argument("--max-length", type=int, help="reject live rows above this token count; never truncate")
    scope = size.add_mutually_exclusive_group(required=True)
    scope.add_argument("--matrix", type=_matrix, action="append", metavar="ROWSxCOLS[:COUNT]",
                       help="target weight shape; repeat for multiple shapes, or use :COUNT")
    scope.add_argument("--layout", type=_layout, action="append", metavar="NAME=ROWSxCOLS[:COUNT],...",
                       help="comma-separated targets; repeat to compare alternative uniform-rank layouts")
    size.add_argument("--capacity-bits-per-param", type=float,
                      help="assumed effective information bits per trained parameter (required for --layout)")
    size.add_argument("--weight-bits", type=int, default=lora_sizer.DEFAULT_WEIGHT_BITS,
                      help="storage bits per adapter weight, not learning capacity (default: 16)")
    size.add_argument("--calibration", help="joint training observations JSONL (required for multiple --matrix targets)")
    size.add_argument("--max-rank", type=int, help="maximum rank (layouts also respect each target dimension)")
    size.add_argument("--mc-samples", type=int, default=0,
                      help="Gaussian SVD samples for theory (default: 0, use Marchenko–Pastur)")
    size.add_argument("--seed", type=int, default=0, help="seed for Gaussian SVD sampling (default: 0)")
    size.add_argument("--target", type=float, default=lora_sizer.DEFAULT_TARGET,
                      help="fraction of dataset bits to fit (default: 0.95)")
    size.add_argument("--check-rank", type=int, help="assess this rank in addition to recommending one")
    size.add_argument("--overcapacity-ratio", type=float, default=2.0,
                      help="warn at this capacity / total dataset bits ratio (default: 2)")
    size.set_defaults(handler=_size_lora)

    args = parser.parse_args(argv)
    try:
        print(json.dumps(args.handler(args), indent=2, allow_nan=False))
    except (ValueError, OSError, RuntimeError, OverflowError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
