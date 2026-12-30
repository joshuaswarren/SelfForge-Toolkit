#!/usr/bin/env python3
"""Teach a post-trained model something new and keep what post-training gave it (WB #304).

    theta_new = theta_post + lambda * (m_rho * (theta_sim_ft - theta_sim))

* ``theta_post``: the post-trained model to update.
* ``theta_sim``: a copy of ``theta_post`` trained briefly on pretraining data, so that it
  learns like a pretrained model again. Here that training is a LoRA adapter, the catalyst
  (``simulate`` applies it; ``catalyst_cache.py`` keeps it for the next data set).
* ``theta_sim_ft``: ``theta_sim`` after training on the new data.
* ``m_rho``: a mask that writes the share ``rho`` of each tensor, ranked by diagonal Fisher.

Only the second update reaches ``theta_post``. The catalyst shapes how the new data is learned
and is subtracted again. This is catalyzed finetuning (arXiv:2612.34081), written from the
paper alone. The paper trains all weights and moves the whole update: the LoRA catalyst and
the mask are additions, and its results do not cover them. With a real pretrained model as
``--sim`` the same formula is grafting (arXiv:2610.05872).

``--fisher-on`` says what Fisher was measured on, and the two choices rank in opposite
directions. ``retained`` (default): the skills to keep, and the lowest entries are written.
``new``: the new data, and the highest entries are written. The file does not record which
it was, so this must match how it was made.

An entry whose Fisher is exactly zero got no gradient at all: an expert that was never
routed, or the embedding of a token that never came up. That is a missing measurement and
not a sign that the weight is free, so it is never written.

All arithmetic is FP32 and only the result is rounded to BF16. An entry that is not written
keeps its exact bits. The mask is ranked once and shared by every lambda.

Usage::

    python3 scripts/catalyst_merge.py simulate --post POST --adapter CATALYST --out SIM
    # train SIM on the new data -> SIM_FT; save accumulate_fisher(POST, ...) on the skills to keep
    python3 scripts/catalyst_merge.py merge --post POST --sim SIM --sim-ft SIM_FT \
        --fisher fisher.safetensors --rho 0.2 --out merged

Exit 0 when written, 44 when the inputs are refused. Nothing is left behind on a refusal.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapter_soup_lab as soup  # noqa: E402
from merge_adapter import copy_base_support_files  # noqa: E402

SCHEMA = "selfforge-catalyst-merge/1"
REFUSE = 44
LAMBDAS = (0.25, 0.5, 0.75, 1.0)
FISHER_ON = ("retained", "new")


class Refused(ValueError):
    """The inputs cannot give a merge that means what it says."""


class Checkpoint(Mapping[str, torch.Tensor]):
    """A safetensors model directory, read one tensor at a time."""

    def __init__(self, path: Path | str):
        from safetensors import safe_open

        self.path = Path(path)
        self.shards: dict[str, list[str]] = {}
        self._file: dict[str, Any] = {}
        for shard in sorted(self.path.glob("*.safetensors")):
            handle = safe_open(str(shard), framework="pt")
            self.shards[shard.name] = list(handle.keys())
            for name in self.shards[shard.name]:
                if name in self._file:
                    raise Refused(f"{self.path}: {name} is in two shards")
                self._file[name] = handle
        if not self._file:
            raise Refused(f"{self.path}: no safetensors weights")
        index = self.path / "model.safetensors.index.json"
        self.indexed = index.is_file()
        if self.indexed:
            missing = set(json.loads(index.read_text())["weight_map"]) - set(self._file)
            if missing:
                raise Refused(f"{self.path}: {len(missing)} indexed tensors are missing, first {min(missing)}")

    def __getitem__(self, name: str) -> torch.Tensor:
        return self._file[name].get_tensor(name)

    def __iter__(self) -> Iterator[str]:
        return iter(self._file)

    def __len__(self) -> int:
        return len(self._file)

    def shape(self, name: str) -> tuple[int, ...]:
        return tuple(self._file[name].get_slice(name).get_shape())


# ---- Fisher -------------------------------------------------------------------------------

def accumulate_fisher(model: torch.nn.Module, loss_fn: Callable[[torch.nn.Module, Any], torch.Tensor],
                      examples: Iterable[Any]) -> dict[str, torch.Tensor]:
    """The mean squared gradient of every trainable parameter, in FP32. Each example gets a
    backward pass of its own: the square of a batch gradient is a different quantity, and it
    shrinks as the examples cancel out."""
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    total = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in params.items()}
    count = 0
    for example in examples:
        model.zero_grad(set_to_none=True)
        loss_fn(model, example).backward()
        for name, param in params.items():
            if param.grad is not None:
                total[name] += param.grad.to(torch.float32).square()
        count += 1
    model.zero_grad(set_to_none=True)
    if not count:
        raise Refused("Fisher needs at least one example")
    return {n: t / count for n, t in total.items()}


def _top(values: torch.Tensor, count: int) -> torch.Tensor:
    """Exactly ``count`` True entries at the largest values. Ties go to the lower index."""
    mask = torch.zeros_like(values, dtype=torch.bool)
    if count == 0:
        return mask
    threshold = values.kthvalue(values.numel() - count + 1).values
    mask |= values > threshold
    ties = (values == threshold).nonzero().flatten()
    mask[ties[: count - int(mask.sum())]] = True
    return mask


def _cpu_fisher_mask(values: torch.Tensor, rho: float, retained: bool) -> torch.Tensor:
    """Partition a private FP32 scratch row; resolve cutoff ties in file order."""
    array = values.detach().numpy()
    if not np.isfinite(array).all() or np.any(array < 0):
        raise Refused("Fisher must be finite and not negative")
    groups = array.reshape(array.shape[0], math.prod(array.shape[1:])) if array.ndim == 3 else array.reshape(1, -1)
    masks = np.empty(groups.shape, dtype=np.bool_)
    requested = math.floor(rho * groups.shape[1] + 0.5)
    for group, mask in zip(groups, masks):
        np.greater(group, 0, out=mask)
        measured = np.count_nonzero(mask)
        count = min(requested, measured)
        if count == measured:
            continue
        if count == 0:
            mask.fill(False)
            continue
        scratch = group.copy()
        if retained:
            scratch[~mask] = np.inf  # exclude unmeasured zeros from the smallest values
            k = count - 1
        else:
            k = group.size - count
        scratch.partition(k)
        threshold = scratch[k]
        if retained:
            mask &= group < threshold
        else:
            np.greater(group, threshold, out=mask)
        missing = count - np.count_nonzero(mask)
        mask[np.flatnonzero(group == threshold)[:missing]] = True
    return torch.from_numpy(masks.reshape(array.shape))


def fisher_mask(fisher: torch.Tensor, rho: float, fisher_on: str = "retained") -> torch.Tensor:
    """m_rho: which entries are written. Each tensor is ranked by itself, and so is each expert
    of a fused ``[experts, out, in]`` tensor, because Fisher grows with how often an expert is
    routed and one ranking for all of them would only compare their traffic."""
    if fisher_on not in FISHER_ON:
        raise Refused(f"fisher_on must be one of {FISHER_ON}, got {fisher_on!r}")
    if not 0.0 < rho <= 1.0:
        raise Refused(f"rho must be above 0 and at most 1, got {rho}")
    values = fisher.to(torch.float32)
    if values.device.type == "cpu":
        return _cpu_fisher_mask(values, rho, fisher_on == "retained")
    if not torch.isfinite(values).all() or (values < 0).any():
        raise Refused("Fisher must be finite and not negative")
    groups = values.flatten(1) if values.dim() == 3 else values.reshape(1, -1)
    written = []
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # a parallel kthvalue has picked a different equal-ranked entry under load
    try:
        for group in groups:
            measured = group > 0
            count = min(int(math.floor(rho * group.numel() + 0.5)), int(measured.sum()))  # half up: a third of four is one
            rank = group if fisher_on == "new" else -group
            mask = _top(torch.where(measured, rank, -math.inf), count)
            assert int(mask.sum()) == count  # the selection is exact, whatever the hardware
            written.append(mask)
    finally:
        torch.set_num_threads(threads)
    return torch.stack(written).reshape(values.shape)


# ---- the merge ----------------------------------------------------------------------------

def merge_tensor(post: torch.Tensor, sim: torch.Tensor, sim_ft: torch.Tensor, mask: torch.Tensor,
                 lam: float) -> torch.Tensor:
    """One tensor of the formula, in FP32."""
    start = post.to(torch.float32)
    delta = sim_ft.to(torch.float32) - sim.to(torch.float32)
    # torch.where, because adding a masked zero would turn -0.0 into +0.0
    return torch.where(mask, start + lam * delta, start)


def _merge_variants(post, sim, sim_ft, mask, written, lambdas, dtype):
    # Even the dense path computes the FP32 delta once per tensor, not
    # once per requested lambda.
    if written > mask.numel() // 2:
        start = post.to(torch.float32)
        delta = sim_ft.to(torch.float32) - sim.to(torch.float32)
        return {lam: torch.where(mask, start + lam * delta, start).to(dtype) for lam in lambdas}

    # Reuse the same selected coordinates, start values and deltas for
    # all variants. Do not add a masked zero to untouched values: that
    # can change signed zero. Keep the original FP32 round trip for FP64.
    indices = mask.reshape(-1).nonzero(as_tuple=True)[0]
    flat = post.reshape(-1)
    start = flat.index_select(0, indices).to(torch.float32)
    delta = (sim_ft.reshape(-1).index_select(0, indices).to(torch.float32)
             - sim.reshape(-1).index_select(0, indices).to(torch.float32))
    held = flat if flat.dtype in (torch.float16, torch.bfloat16, torch.float32) else flat.to(torch.float32)
    held = held.to(dtype)
    merged = {}
    for lam in lambdas:
        result = held.clone()
        result.index_copy_(0, indices, (start + lam * delta).to(dtype))
        merged[lam] = result.reshape(post.shape)
    return merged


def _check_lambdas(lambdas: Sequence[float]) -> list[float]:
    values = [float(lam) for lam in lambdas]
    if not values or len(set(values)) != len(values) or not all(0 < v <= 1 for v in values):
        raise Refused(f"lambdas must be different, above 0 and at most 1, got {list(lambdas)}")
    return values


def merge(post: Mapping[str, torch.Tensor], sim: Mapping[str, torch.Tensor], sim_ft: Mapping[str, torch.Tensor],
          fisher: Mapping[str, torch.Tensor], *, rho: float, fisher_on: str = "retained", lambdas: Sequence[float] = LAMBDAS,
          dtype: torch.dtype = torch.bfloat16, names: Iterable[str] | None = None,
          report: dict[str, Any] | None = None) -> Iterator[tuple[str, dict[float, torch.Tensor]]]:
    """Yield ``(name, {lambda: tensor})`` for every tensor of ``post``. ``report`` collects the
    counts. Read ``check_report`` after the last tensor: a merge that changed nothing is refused."""
    lambdas = _check_lambdas(lambdas)
    if set(sim) != set(sim_ft):
        raise Refused(f"sim and sim_ft differ in {len(set(sim) ^ set(sim_ft))} tensors, first {min(set(sim) ^ set(sim_ft))}")
    if set(sim) - set(post):
        raise Refused(f"{len(set(sim) - set(post))} updated tensors are not in post, first {min(set(sim) - set(post))}")
    counts = report if report is not None else {}
    counts.update(entries=0, written=0, unmeasured=0, not_simulated=[], by_class={}, changed={lam: 0 for lam in lambdas})
    for name in names if names is not None else post:
        start = post[name]
        if not start.is_floating_point():
            yield name, {lam: start for lam in lambdas}  # hash buffers and packed weights: never cast
            continue
        if not torch.isfinite(start).all():
            raise Refused(f"{name}: post is not finite")
        plain = start.to(dtype)
        if name not in sim:
            counts["not_simulated"].append(name)
            yield name, {lam: plain for lam in lambdas}
            continue
        before, after = sim[name], sim_ft[name]
        if not (start.shape == before.shape == after.shape):
            raise Refused(f"{name}: shapes differ: {tuple(start.shape)}, {tuple(before.shape)}, {tuple(after.shape)}")
        if not (before.is_floating_point() and after.is_floating_point()):
            raise Refused(f"{name}: post is a float tensor and the simulated model's is not")
        if not (torch.isfinite(before).all() and torch.isfinite(after).all()):
            raise Refused(f"{name}: the simulated model is not finite")
        counts["entries"] += start.numel()
        if torch.equal(before, after):
            yield name, {lam: plain for lam in lambdas}
            continue
        if name not in fisher:
            raise Refused(f"{name}: training changed it, and it has no Fisher values")
        values = fisher[name]
        if values.shape != start.shape:
            raise Refused(f"{name}: Fisher has shape {tuple(values.shape)}, the weight {tuple(start.shape)}")
        mask = fisher_mask(values, rho, fisher_on)
        written = int(torch.count_nonzero(mask))
        merged = _merge_variants(start, before, after, mask, written, lambdas, dtype)
        for lam, tensor in merged.items():
            if not torch.isfinite(tensor).all():
                raise Refused(f"{name}: lambda {lam} overflows {dtype}")
            counts["changed"][lam] += int(torch.count_nonzero(tensor != plain))
        counts["written"] += written
        counts["unmeasured"] += int(torch.count_nonzero(values == 0))
        kind = soup.classify_tensor_key(name)
        counts["by_class"][kind] = counts["by_class"].get(kind, 0) + written
        yield name, merged


def check_report(report: Mapping[str, Any]) -> None:
    """Refuse a merge that would ship the old model under a new name."""
    if not report["written"]:
        raise Refused("the mask writes nothing: every changed tensor has zero Fisher, or rho is too small")
    lost = [lam for lam, changed in report["changed"].items() if not changed]
    if lost:
        raise Refused(f"every update at lambda {lost} is smaller than one rounding step of the output type")


# ---- the simulated model ------------------------------------------------------------------

def catalyst_targets(names: Iterable[str], adapter: Mapping[str, torch.Tensor],
                     config: Mapping[str, Any]) -> dict[str, tuple[str, str]]:
    """Weight name -> its (lora_A key, lora_B key). Every key of the adapter must land on
    exactly one weight. A key that is skipped would give a weaker catalyst and no error."""
    unsupported = [k for k in ("rank_pattern", "alpha_pattern", "modules_to_save", "use_dora", "fan_in_fan_out") if config.get(k)]
    if unsupported or config.get("bias", "none") != "none":
        raise Refused(f"adapter uses {unsupported or ['bias']}, which this merge does not apply")
    known, found = set(names), {}
    try:
        pairs = soup._lora_pairs(adapter)
    except ValueError as exc:
        # _lora_pairs refuses strays and orphans first; keep the caller-visible Refused
        raise Refused(f"adapter has tensors that are not LoRA pairs: {exc}") from None
    stray = set(adapter) - {k for _, a, b in pairs for k in (a, b)}
    if stray:
        raise Refused(f"adapter has {len(stray)} tensors that are not LoRA pairs, first {min(stray)}")
    for prefix, key_a, key_b in pairs:
        path = prefix.removeprefix("base_model.model.")
        # A text-only class and the full class name the same layers with and without this segment.
        forms = {path, path.replace("model.", "model.language_model.", 1), path.replace("language_model.", "", 1),
                 re.sub(r"^model\.model\.", "model.", path)}
        hits = sorted(f"{form}.weight" for form in forms if f"{form}.weight" in known)
        if len(hits) != 1:
            raise Refused(f"{prefix} matches {len(hits)} weights of the model")
        if hits[0] in found:
            raise Refused(f"two adapter modules match {hits[0]}")
        found[hits[0]] = (key_a, key_b)
    return found


def catalyst_delta(adapter: Mapping[str, torch.Tensor], keys: tuple[str, str], config: Mapping[str, Any]) -> torch.Tensor:
    """The weight change of one LoRA pair, in FP32."""
    rank, alpha = int(config["r"]), float(config["lora_alpha"])
    if adapter[keys[0]].shape[0] != rank:
        raise Refused(f"{keys[0]} has rank {adapter[keys[0]].shape[0]}, the config says {rank}")
    if config.get("use_rslora"):
        alpha *= math.sqrt(rank)  # alpha / sqrt(rank) instead of alpha / rank
    deltas, _ = soup.lora_to_effective_deltas({k: adapter[k] for k in keys}, lora_alpha=alpha, r=rank)
    return next(iter(deltas.values())).to(torch.float32)


def simulate(post: Mapping[str, torch.Tensor], adapter: Mapping[str, torch.Tensor], config: Mapping[str, Any], *,
             dtype: torch.dtype = torch.bfloat16, names: Iterable[str] | None = None) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield every tensor of ``theta_sim = theta_post + catalyst``."""
    targets = catalyst_targets(post, adapter, config)
    for name in names if names is not None else post:
        weight = post[name]
        if name in targets:
            delta = catalyst_delta(adapter, targets[name], config)
            if delta.shape != weight.shape:
                raise Refused(f"{name}: the adapter gives {tuple(delta.shape)}, the model has {tuple(weight.shape)}")
            weight = weight.to(torch.float32) + delta
        yield name, weight.to(dtype) if weight.is_floating_point() else weight


# ---- directories --------------------------------------------------------------------------

def _write_model(source: Checkpoint, out: Path, tensors: Mapping[str, dict[str, torch.Tensor]], receipt: Mapping[str, Any],
                 dtype_name: str) -> None:
    """Finish a model directory whose shards are already on disk."""
    if source.indexed:
        size = sum(t for shard in tensors.values() for t in shard.values())
        weight_map = {name: shard for shard, names in tensors.items() for name in names}
        (out / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": size}, "weight_map": weight_map}, indent=2, sort_keys=True) + "\n")
    copy_base_support_files(str(source.path), out)
    for name in ("config.json", "generation_config.json"):
        if (source.path / name).is_file():
            shutil.copy2(source.path / name, out / name)
    config = out / "config.json"
    if config.is_file():
        config.write_text(re.sub(r'("(?:torch_)?dtype"\s*:\s*)"(?:float32|float16|bfloat16)"', rf'\1"{dtype_name}"', config.read_text()))
    (out / "catalyst_merge.json").write_text(json.dumps(receipt, indent=2) + "\n")


def _write(source: Checkpoint, out: Path, variants: Mapping[str, Any],
           stream: Callable[[list[str]], Iterator[tuple[str, Mapping[Any, torch.Tensor]]]],
           receipt: Callable[[str], Mapping[str, Any]]) -> None:
    """Write one model directory for each variant, shard by shard, and show them only when all
    are complete. ``variants`` maps a directory name to its key in the streamed tensors."""
    from safetensors.torch import save_file

    if out.exists():
        raise Refused(f"{out} exists already")
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{out.name}-", dir=out.parent))
    try:
        sizes: dict[str, dict[str, dict[str, int]]] = {v: {} for v in variants}
        for shard, names in source.shards.items():
            held: dict[str, dict[str, torch.Tensor]] = {v: {} for v in variants}
            for name, tensors in stream(names):
                for variant, key in variants.items():
                    held[variant][name] = tensors[key].contiguous()
            for variant, tensors in held.items():
                (work / variant).mkdir(exist_ok=True)
                save_file(tensors, str(work / variant / shard), metadata={"format": "pt"})
                sizes[variant][shard] = {n: t.numel() * t.element_size() for n, t in tensors.items()}
        for variant in variants:
            _write_model(source, work / variant, sizes[variant], receipt(variant), "bfloat16")
        os.chmod(work, 0o755)  # mkdtemp makes it private
        os.rename(work, out)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise


def merge_dirs(post: Path, sim: Path, sim_ft: Path, fisher: Path, out: Path, *, rho: float, fisher_on: str = "retained",
               lambdas: Sequence[float] = LAMBDAS) -> dict[str, Any]:
    """Write ``out/lambda-<value>/`` for each lambda and return the receipt."""
    from safetensors.torch import load_file

    if out.exists():
        raise Refused(f"{out} exists already")
    lambdas = _check_lambdas(lambdas)
    start, before, after = Checkpoint(post), Checkpoint(sim), Checkpoint(sim_ft)
    if set(before) != set(after):  # before the fisher file, so the cheaper mistake is reported first
        raise Refused(f"sim and sim_ft differ in {len(set(before) ^ set(after))} tensors, first {min(set(before) ^ set(after))}")
    values = load_file(str(fisher))
    totals: dict[str, Any] = {"entries": 0, "written": 0, "unmeasured": 0, "not_simulated": [], "by_class": {},
                              "changed": {lam: 0 for lam in lambdas}}

    def stream(names: list[str]) -> Iterator[tuple[str, Mapping[Any, torch.Tensor]]]:
        part: dict[str, Any] = {}
        yield from merge(start, before, after, values, rho=rho, fisher_on=fisher_on, lambdas=lambdas, names=names, report=part)
        for key in ("entries", "written", "unmeasured", "not_simulated"):
            totals[key] += part[key]
        for key in ("by_class", "changed"):
            for item, count in part[key].items():
                totals[key][item] = totals[key].get(item, 0) + count

    def receipt(variant: str) -> dict[str, Any]:
        check_report(totals)
        lam = variants[variant]
        return {"schema": SCHEMA, "lambda": lam, "rho": rho, "fisher_on": fisher_on,
                "post": str(post), "sim": str(sim), "sim_ft": str(sim_ft), "fisher": str(fisher),
                **{k: totals[k] for k in ("entries", "written", "unmeasured", "by_class", "not_simulated")},
                "changed_after_rounding": totals["changed"][lam]}

    variants = {f"lambda-{lam:g}": lam for lam in lambdas}
    if len(variants) != len(lambdas):
        raise Refused(f"lambdas {lambdas} are too close to name apart")
    _write(start, out, variants, stream, receipt)
    return {variant: receipt(variant) for variant in variants}


def simulate_dir(post: Path, adapter: Path, out: Path) -> None:
    if out.exists():
        raise Refused(f"{out} exists already")
    start = Checkpoint(post)
    weights, config = soup.load_adapter_dir(adapter)
    work = out.with_name(out.name + ".parts")
    _write(start, work, {"sim": "sim"}, lambda names: ((n, {"sim": t}) for n, t in simulate(start, weights, config, names=names)),
           lambda _: {"schema": SCHEMA, "post": str(post), "catalyst": str(adapter)})
    try:
        os.rename(work / "sim", out)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="LoRA-catalyzed, Fisher-masked continual learning merge (WB #304)")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("simulate", help="write theta_sim = theta_post + catalyst adapter")
    p.add_argument("--post", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("merge", help="write one merged model for each lambda")
    for flag in ("--post", "--sim", "--sim-ft", "--fisher", "--out"):
        p.add_argument(flag, type=Path, required=True)
    p.add_argument("--fisher-on", choices=FISHER_ON, default="retained",
                   help="what Fisher was measured on. retained: write its lowest entries (default); new: write its highest")
    p.add_argument("--rho", type=float, required=True, help="share of each tensor that is written; the rest is protected")
    p.add_argument("--lambdas", type=float, nargs="+", default=list(LAMBDAS))
    args = ap.parse_args(argv)
    try:
        if args.command == "simulate":
            simulate_dir(args.post, args.adapter, args.out)
            print(json.dumps({"wrote": str(args.out)}))
        else:
            receipts = merge_dirs(args.post, args.sim, args.sim_ft, args.fisher, args.out,
                                  rho=args.rho, fisher_on=args.fisher_on, lambdas=args.lambdas)
            print(json.dumps(receipts, indent=2))
    except (Refused, OSError) as error:
        print(json.dumps({"refused": str(error)}))
        return REFUSE
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
