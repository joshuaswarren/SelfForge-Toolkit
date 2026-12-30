#!/usr/bin/env python3
"""Zero-init Embedding Skip Connections for a pretrained model, and a diagnostic (WB #330).

Embedding Skip Connections (ESC; Abreu, Pagnoni, Fazel-Zarandi, Lewis,
Bhosale, Gonugondla, Rajput, *Residual Stream Expansion in Practice: Costs,
Trade-offs, and Embedding Skip Connections*, arXiv:2612.36000v1, FAIR at
Meta; written from the paper alone, no code was released) add the normalized
token embedding to the residual stream before every layer after the first,
through one learned scalar per layer::

    e = RMSNorm_E(u)                     u = the token embedding, one norm for all layers
    h(0) = alpha_0 * u
    h(l) <- h(l) + alpha_l * e           l = 1 .. L-1, before the layer's sublayers

and, for a model with n residual streams (the paper's mHC and Gated Residual
sections), one scalar per layer and stream: ``h_i <- h_i + alpha_{l,i} * e``.

The paper trains from scratch and starts every ``alpha`` at 1. This toolkit
post-trains models that already work, so everything here starts at **zero**
and zero is the pretrained model:

* ``alpha`` (``[L-1, n]``) starts at 0: no shortcut.
* ``scale_delta`` (``[n]``): the embedding scale is ``1 + scale_delta``.
* ``gain_delta`` (``[d]``): the shortcut norm's gain is ``1 + gain_delta``.

So an untrained ESC leaves every logit equal to the base model's, weight
decay pulls toward the pretrained function instead of away from it, and the
gradient of ``alpha`` at zero says, before any training, how much each layer
would gain from seeing the embedding again. ``diagnose`` measures that.

Attached through forward hooks, like the LoRA in ``scripts/gen81_train.py``:
the model's own modules and state dict are untouched, and the parameters go
to any optimizer next to an adapter's (``gen81_train.fit`` takes them as is).

What a reader should know before relying on it:

* The shortcut reads the embedding with a stop-gradient. Every trainer here
  freezes the base, so nothing changes for them; it is also what lets one
  stored embedding serve every layer under gradient checkpointing.
* A scalar belongs to a layer *module*. A looped model (GLM-5.4's
  ``glm_loop``) runs a module once per cycle and adds its shortcut each time,
  with the same scalar, as it reuses every other weight of that layer.
* The embedding scale multiplies the first layer's input. That is the token
  embedding in a rotary model (Qwen4, GLM-5.4); a model that adds position
  embeddings before the first layer has those scaled too. Pass
  ``embedding_scale=False`` to leave it out.
* A trained ESC cannot be merged into checkpoint weights: it is a new term in
  the forward pass. ``catalyst_merge``, GGUF and MLX export do not carry it,
  which is why ``gen81_train`` has no flag for it.
* With gradient checkpointing on, a backward must run before the next
  forward, as it does in ``gen81_train.fit``: a checkpointed layer replays its
  shortcut from the embedding of the latest forward.

Usage::

    python3 scripts/esc_skip.py plan --config MODEL/config.json
    python3 scripts/esc_skip.py diagnose --model MODEL --corpus ROWS.jsonl --out receipt.json

Exit 0 when written, 44 when an input is refused.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

SCHEMA = "selfforge-esc/1"
PLAN_SCHEMA = "selfforge-esc-plan/1"
DIAGNOSTIC_SCHEMA = "selfforge-esc-diagnostic/1"
REFUSE = 44
EPS = 1e-6
# No model has a count this large. Past it, a config's number would be turned into a tuple that long.
MAX_COUNT = 1 << 20
# Where a decoder's layer list lives, tried in order when ``layers`` is not given.
LAYER_PATHS = ("model.language_model.layers", "language_model.layers", "model.layers",
               "transformer.h", "layers")
# (prelude, loop, coda, cycles) under the two published namings: GLM-5.4's glm_loop and Dory2.0's.
LOOP_KEYS = (("loop_prelude_layers", "loop_layers", "loop_coda_layers", "loop_cycles"),
             ("n_input_layers", "n_recurrent_layers", "n_output_layers", "n_recurrent_loops"))


class Refused(ValueError):
    """An input this module will not work on; the CLI exits 44."""


# ---- the plan: what ESC adds to a model, from its config alone -----------------------------

def _count(value: Any, name: str, minimum: int) -> int:
    if type(value) is not int or not minimum <= value <= MAX_COUNT:
        raise Refused(f"{name} must be an integer from {minimum} to {MAX_COUNT}, got {value!r}")
    return value


def loop_invocations(config: Mapping[str, Any], modules: int) -> tuple[int, ...]:
    """How many times each layer module runs per token: all ones unless the
    config describes a looped model, in which case the loop region runs once
    per cycle. A config naming only some of the loop keys is refused, and so
    is one that describes two different loops under the two namings, or a
    ``glm_loop`` config that names no loop at all."""
    found = []
    for keys in LOOP_KEYS:
        present = [k for k in keys if config.get(k) is not None]
        if not present:
            continue
        if len(present) != len(keys):
            raise Refused(f"loop config names {present} but not {sorted(set(keys) - set(present))}")
        prelude, loop, coda = (_count(config[k], k, 0) for k in keys[:3])
        cycles = _count(config[keys[3]], keys[3], 1)
        if prelude + loop + coda != modules:
            raise Refused(f"loop regions (prelude {prelude} + loop {loop} + coda {coda}) do not "
                          f"add up to the {modules} layers")
        found.append((1,) * prelude + (cycles,) * loop + (1,) * coda)
    if len(set(found)) > 1:
        raise Refused("the config describes two different loops, one under each naming")
    if not found and config.get("model_type") in ("glm_loop", "glm_loop_text"):
        raise Refused(f"a {config['model_type']} config must name its loop: {list(LOOP_KEYS[0])}")
    return found[0] if found else (1,) * modules


@dataclass(frozen=True)
class EscPlan:
    """What ESC adds to one model. ``invocations[l]`` is how often layer
    module ``l`` runs per token."""

    modules: int
    streams: int
    hidden: int
    invocations: tuple[int, ...]
    embedding_scale: bool = True

    def __post_init__(self) -> None:
        _count(self.modules, "modules", 2)
        _count(self.streams, "streams", 1)
        _count(self.hidden, "hidden", 1)
        if len(self.invocations) != self.modules:
            raise Refused(f"{len(self.invocations)} invocation counts for {self.modules} layers")
        if self.embedding_scale and self.invocations[0] != 1:
            raise Refused("the first layer is inside the loop, so the embedding scale would be "
                          "applied on every cycle; pass embedding_scale=False")

    def summary(self) -> dict[str, Any]:
        scalars = (self.modules - 1) * self.streams
        scale = self.streams if self.embedding_scale else 0
        return {
            "schema": PLAN_SCHEMA, "modules": self.modules, "streams": self.streams,
            "hidden": self.hidden, "steps": sum(self.invocations),
            "looped_modules": sum(1 for n in self.invocations if n > 1),
            "shortcut_scalars": scalars, "embedding_scale_scalars": scale,
            "norm_gain": self.hidden, "parameters": scalars + scale + self.hidden,
            "shortcut_additions_per_token": sum(self.invocations[1:]),
        }


def plan_from_config(config: Mapping[str, Any], *, embedding_scale: bool = True) -> EscPlan:
    """Read a Hugging Face ``config.json`` (the text tower's, when nested)."""
    text = config.get("text_config")
    if text is None:
        text = config
    if not isinstance(text, Mapping):
        raise Refused("text_config is not a mapping")
    modules = _count(text.get("num_hidden_layers"), "num_hidden_layers", 2)
    return EscPlan(modules=modules, streams=_count(text.get("hc_count", 1), "hc_count", 1),
                   hidden=_count(text.get("hidden_size"), "hidden_size", 1),
                   invocations=loop_invocations(text, modules), embedding_scale=embedding_scale)


# ---- the shortcut itself --------------------------------------------------------------------

def _resolve(model: torch.nn.Module, path: str) -> torch.nn.Module | None:
    node: Any = model
    for part in path.split("."):
        node = getattr(node, part, None)
        if node is None:
            return None
    return node if isinstance(node, torch.nn.Module) else None


def _config_dict(model: torch.nn.Module) -> dict[str, Any]:
    config = getattr(model, "config", None)
    if config is None:
        return {}
    data = config.to_dict() if hasattr(config, "to_dict") else dict(config)
    text = data.get("text_config")
    return dict(text) if isinstance(text, Mapping) else data


class EmbeddingSkip(torch.nn.Module):
    """The ESC parameters of one model and the hooks that apply them.

    Build it with ``attach``. All three parameters start at zero, which is the
    base model. ``remove()`` takes the hooks off again.
    """

    def __init__(self, plan: EscPlan, *, layers: str, embedding: str | None, eps: float = EPS):
        super().__init__()
        # The norm runs in float32. A smaller eps is 0 there, and a zero embedding (a padding row) gives
        # 0 * inf = NaN, also at zero-init. A larger one is inf and turns every shortcut into 0.
        limits = torch.finfo(torch.float32)
        if type(eps) not in (int, float) or not limits.tiny <= eps <= limits.max:
            raise Refused(f"eps must be a number float32 can hold, from {limits.tiny:.3g} to "
                          f"{limits.max:.3g}, got {eps!r}")
        self.plan = plan
        self.layers_path = layers
        self.embedding_path = embedding
        self.eps = float(eps)
        self.alpha = torch.nn.Parameter(torch.zeros(plan.modules - 1, plan.streams))
        self.gain_delta = torch.nn.Parameter(torch.zeros(plan.hidden))
        self.scale_delta = (torch.nn.Parameter(torch.zeros(plan.streams))
                            if plan.embedding_scale else None)
        self._handles: list = []
        self._normed: torch.Tensor | None = None
        self._first_runs = 0  # runs of the first layer since the stored embedding was looked up
        # Lookups that were not stored, since the last run of any layer: (the latest, how many).
        self._pending: tuple[torch.Tensor | None, int] = (None, 0)
        self._enabled = True
        self._probe: dict[int, dict[str, Any]] | None = None

    # -- state ------------------------------------------------------------------------------

    def is_zero(self) -> bool:
        """True while every parameter is exactly zero: the base model."""
        return all(not bool(p.detach().ne(0).any()) for p in self.parameters())

    @contextlib.contextmanager
    def disabled(self):
        """Run the model as if nothing were attached."""
        before, self._enabled = self._enabled, False
        try:
            yield self
        finally:
            self._enabled = before

    @contextlib.contextmanager
    def probing(self, store: dict[int, dict[str, Any]]):
        """Collect per-layer stream statistics into ``store`` (see ``diagnose``)."""
        before, self._probe = self._probe, store
        try:
            yield store
        finally:
            self._probe = before

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []
        self.reset()

    def __getstate__(self) -> dict[str, Any]:
        """What a copy or a pickle of the model takes along: the parameters and the hooks, not the prompt
        in flight, nor a ``disabled()`` or ``probing()`` block, which the copy could never leave."""
        return {**self.__dict__, "_normed": None, "_first_runs": 0, "_pending": (None, 0),
                "_enabled": True, "_probe": None}

    def reset(self) -> None:
        """Forget the stored embedding. A forward through the attached model does this itself."""
        self._normed = None
        self._first_runs = 0
        self._pending = (None, 0)

    # -- hooks ------------------------------------------------------------------------------

    def _reset(self, _module, _args, _kwargs) -> None:
        self.reset()

    def _restart(self, _module, args, kwargs) -> None:
        """The pre-hook of the modules between the attached one and the layers. ``_before_layer`` cannot see
        that the last forward failed after its lookup and before the first layer: that layer never ran. A
        module that is given token ids has yet to look them up, so an embedding no layer has read is stale."""
        ids = args[0] if args else kwargs.get("input_ids")
        if (self._first_runs == 0 and isinstance(ids, torch.Tensor) and not ids.is_floating_point()
                and kwargs.get("inputs_embeds") is None):
            self.reset()

    def _finish(self, _module, _args, _output) -> None:
        # The attached model's forward is over, or it failed. A lookup it made after its last layer (a
        # multi-token prediction head) belongs to no later forward. The stored embedding stays for the
        # layers that gradient checkpointing runs again.
        self._pending = (None, 0)

    def _capture(self, _module, _inputs, output) -> None:
        # The first embedding lookup of a forward is the token embedding; a
        # later call (a per-layer embedding table sharing the module) is not.
        # A caller that enters below the attached module (``model.model(ids)``)
        # never fires ``_reset``, and would otherwise get the previous prompt's
        # embedding in its shortcuts.
        if not self._enabled or not isinstance(output, torch.Tensor):
            return
        if self._normed is None:
            self._store(output)
        else:
            # A later lookup of this forward, or the token lookup of a new forward that entered below the
            # attached module. Only the first layer can tell: it does not run again within one forward.
            # Every one is counted. Until the first layer runs, the stored embedding stays for the layers
            # that gradient checkpointing runs again.
            self._pending = (output, self._pending[1] + 1)

    def _store(self, output: torch.Tensor) -> None:
        self._first_runs = 0
        self._pending = (None, 0)
        # Half-precision embeddings are normalized in FP32; FP32 and FP64 keep their own width.
        u = output.detach().to(torch.promote_types(output.dtype, torch.float32))
        self._normed = u * torch.rsqrt(u.square().mean(-1, keepdim=True) + self.eps)

    def _before_layer(self, index: int, _module, args, kwargs):
        """The pre-hook of layer ``index``, registered as a ``partial`` of this method. ``copy.deepcopy``
        gives the copied model a partial of the copied ESC. It shares a closure as it is, so with one the
        copy read the original's prompt and parameters."""
        streams, hidden = self.plan.streams, self.plan.hidden
        if not self._enabled:
            return None
        lookup, lookups = self._pending
        self._pending = (None, 0)
        if index == 0:
            # The first layer has run its full count on the stored embedding and is entered again after
            # a lookup: the stored embedding is the previous prompt's. With two lookups, one is not this
            # forward's token embedding: it is what the last forward looked up after its layers, a lookup
            # outside any forward, or a second table read before the first layer. Which one is a guess.
            if lookup is not None and self._first_runs >= self.plan.invocations[0]:
                if lookups > 1:
                    self.reset()
                    raise Refused(f"{lookups} embeddings were looked up between the last forward's layers "
                                  "and this one's first layer, so the token embedding cannot be told "
                                  "apart; call the model that was attached, or reset() before a call "
                                  "that enters below it")
                self._store(lookup)
            self._first_runs += 1
        if args and isinstance(args[0], torch.Tensor):
            h = args[0]
        elif isinstance(kwargs.get("hidden_states"), torch.Tensor):
            h = kwargs["hidden_states"]
        else:
            raise Refused(f"layer {index} was called without a hidden-state tensor")
        normed = self._normed
        if normed is None:
            named = ("" if self.embedding_path is None else
                     f", and embedding= must name the table they are looked up in (it names {self.embedding_path!r})")
            raise Refused(f"layer {index} ran before any token embedding was looked up; ESC "
                          "needs input_ids, not inputs_embeds" + named)
        if h.shape[-1] != streams * hidden or h.shape[:-1] != normed.shape[:-1]:
            raise Refused(f"layer {index} got a stream of shape {tuple(h.shape)} for an "
                          f"embedding of shape {tuple(normed.shape)} and {streams} stream(s) "
                          f"of width {hidden}")
        normed = normed.to(h.device)
        if self._probe is not None:
            self._record(index, h, normed)
        if index == 0:
            if self.scale_delta is None:
                return None
            # Only the product is rounded to the stream's type. The factor itself is 1 in bfloat16 for
            # every scale_delta from -0.0019 to 0.0039, which is all a small learning rate reaches.
            wide = torch.promote_types(h.dtype, torch.float32)
            factor = (1.0 + self.scale_delta).to(device=h.device, dtype=wide)
            out = (h.to(wide).unflatten(-1, (streams, hidden)) * factor.unsqueeze(-1)).flatten(-2).to(h.dtype)
        else:
            coefficient = self.alpha[index - 1].unsqueeze(-1) * (1.0 + self.gain_delta)
            shortcut = normed.unsqueeze(-2) * coefficient.to(h.device)
            out = h + shortcut.flatten(-2).to(h.dtype)
        if args and isinstance(args[0], torch.Tensor):
            return (out, *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": out}

    def _record(self, index: int, h: torch.Tensor, normed: torch.Tensor) -> None:
        with torch.no_grad():
            streams = h.detach().to(normed.dtype).unflatten(-1, (self.plan.streams, self.plan.hidden))
            reduce = tuple(i for i in range(streams.dim()) if i != streams.dim() - 2)
            rms = streams.square().mean(reduce).sqrt()
            cosine = torch.nn.functional.cosine_similarity(
                streams, normed.unsqueeze(-2), dim=-1, eps=1e-12)
            cosine = cosine.mean(tuple(range(cosine.dim() - 1)))
        slot = self._probe.setdefault(  # type: ignore[union-attr]
            index, {"calls": 0, "rms": torch.zeros_like(rms), "cosine": torch.zeros_like(cosine)})
        slot["calls"] += 1
        slot["rms"] += rms
        slot["cosine"] += cosine

    # -- save and load ----------------------------------------------------------------------

    def config(self) -> dict[str, Any]:
        return {"schema": SCHEMA, "layers": self.layers_path, "embedding": self.embedding_path,
                "modules": self.plan.modules, "streams": self.plan.streams,
                "hidden": self.plan.hidden, "embedding_scale": self.plan.embedding_scale,
                "eps": self.eps}

    def save(self, out: Path | str) -> Path:
        from safetensors.torch import save_file

        out = Path(out)
        tensors = {f"esc.{name}": p.detach().cpu().contiguous()
                   for name, p in self.named_parameters()}
        for name, tensor in tensors.items():
            if not bool(torch.isfinite(tensor).all()):
                raise Refused(f"{name} is not finite; not saving it")
        out.mkdir(parents=True, exist_ok=True)
        # The eps is in both files. It is the one setting that the tensors' names and shapes do not give away,
        # and a save that stops between the two files leaves the new tensors with the old config. It is the only
        # metadata: safetensors writes two entries in a random order, and the same ESC would give other bytes.
        _replace(out / "esc_model.safetensors",
                 lambda tmp: save_file(tensors, str(tmp), metadata={"eps": repr(self.eps)}))
        _replace(out / "esc_config.json",
                 lambda tmp: tmp.write_text(json.dumps(self.config(), indent=2) + "\n"))
        return out


def _replace(path: Path, write: Callable[[Path], Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _home(table: torch.nn.Module, weight: torch.Tensor) -> torch.device:
    """Where the ESC parameters live: with the token embedding. A table that accelerate keeps on disk, or
    in the memory of another device, has a ``meta`` placeholder for a weight: a shape and no values.
    Parameters moved there could not be read, saved or trained. Then it is where accelerate runs the table."""
    if weight.device.type != "meta":
        return weight.device
    runs_on = getattr(getattr(table, "_hf_hook", None), "execution_device", None)
    return torch.device("cpu" if runs_on is None else runs_on)


def attach(model: torch.nn.Module, *, layers: str | None = None, embedding: str | None = None,
           streams: int | None = None, embedding_scale: bool = True,
           eps: float = EPS) -> EmbeddingSkip:
    """Attach a zero-init ESC to ``model`` and return it.

    ``layers`` is the dotted path of the decoder's layer list (found among
    ``LAYER_PATHS`` when omitted), ``embedding`` that of the token embedding
    (``model.get_input_embeddings()`` when omitted), and ``streams`` the
    number of residual streams (the config's ``hc_count`` when omitted, else
    1). The model's own parameters and ``requires_grad`` flags are untouched.
    """
    if attached(model) is not None:
        raise Refused("this model already has an ESC attached; remove() it first (attached(model) "
                      "returns it)")
    path = layers
    if path is None:
        path = next((p for p in LAYER_PATHS
                     if isinstance(_resolve(model, p), torch.nn.ModuleList)), None)
        if path is None:
            raise Refused(f"no layer list at any of {list(LAYER_PATHS)}; pass layers=")
    stack = _resolve(model, path)
    if not isinstance(stack, (torch.nn.ModuleList, torch.nn.Sequential)):
        raise Refused(f"{path!r} is not a layer list of this model")
    modules = list(stack)
    if len({id(m) for m in modules}) != len(modules):
        raise Refused(f"{path!r} lists the same module twice; a looped model must list each "
                      "layer once and call it again")
    if embedding is not None:
        table = _resolve(model, embedding)
    else:
        table = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    weight = getattr(table, "weight", None)
    if table is None or not isinstance(weight, torch.Tensor) or weight.dim() != 2:
        raise Refused("no token embedding table found; pass embedding=")
    config = _config_dict(model)
    if streams is None:
        streams = config.get("hc_count", 1)
    plan = EscPlan(modules=len(modules), streams=streams, hidden=int(weight.shape[1]),
                   invocations=loop_invocations(config, len(modules)),
                   embedding_scale=embedding_scale)
    esc = EmbeddingSkip(plan, layers=path, embedding=embedding, eps=eps).to(_home(table, weight))
    esc._handles = [model.register_forward_pre_hook(esc._reset, with_kwargs=True),
                    model.register_forward_hook(esc._finish, always_call=True),
                    table.register_forward_hook(esc._capture)]
    names = path.split(".")
    parents = [_resolve(model, ".".join(names[:depth])) for depth in range(1, len(names))]
    esc._handles += [module.register_forward_pre_hook(esc._restart, with_kwargs=True)
                     for module in parents if module is not None]
    esc._handles += [module.register_forward_pre_hook(functools.partial(esc._before_layer, index), with_kwargs=True)
                     for index, module in enumerate(modules)]
    return esc


def attached(model: torch.nn.Module) -> EmbeddingSkip | None:
    """The ESC attached to ``model``, or None. For a caller that no longer holds what ``attach`` returned.

    It is read off the layers' hooks, so it is the same one through a wrapper (PEFT) as on the model
    inside it, and a deep copy of a model has a copy of its ESC."""
    for module in model.modules():
        for hook in module._forward_pre_hooks.values():
            owner = getattr(getattr(hook, "func", None), "__self__", None)
            if isinstance(owner, EmbeddingSkip):
                return owner
    return None


def _saved_fields(saved: Mapping[str, Any], source: Path) -> dict[str, Any]:
    """The ``attach`` arguments in a saved config, each of the type ``save`` wrote. A hand-edited
    ``"embedding_scale": "false"`` is a true value to ``bool``, and a path that is a number has no parts."""
    kinds = {"layers": (str,), "embedding": (str, type(None)), "streams": (int,),
             "embedding_scale": (bool,), "eps": (float,)}
    for key, kind in kinds.items():
        if type(saved.get(key)) not in kind:
            raise Refused(f"{source}: {key} is {saved.get(key)!r}, expected "
                          f"{' or '.join('null' if k is type(None) else k.__name__ for k in kind)}")
    return {key: saved[key] for key in kinds}


def load(model: torch.nn.Module, source: Path | str) -> EmbeddingSkip:
    """Attach the ESC saved at ``source`` to ``model``. A file written for a
    model of another shape is refused, and the model is left without hooks."""
    from safetensors import safe_open

    source = Path(source)
    try:
        saved = json.loads((source / "esc_config.json").read_text())
    except (OSError, ValueError) as error:
        raise Refused(f"{source}: cannot read esc_config.json: {error}") from error
    if not isinstance(saved, dict) or saved.get("schema") != SCHEMA:
        raise Refused(f"{source}: not a {SCHEMA} record")
    try:
        with safe_open(str(source / "esc_model.safetensors"), "pt") as file:
            tensors = {name: file.get_tensor(name) for name in file.keys()}
            eps = (file.metadata() or {}).get("eps")  # None in a file from before it was written there
    except Exception as error:  # safetensors raises its own error types for a damaged file
        raise Refused(f"{source}: cannot read esc_model.safetensors: {error}") from error
    fields = _saved_fields(saved, source)
    if eps not in (None, repr(fields["eps"])):
        raise Refused(f"{source}: esc_config.json has eps {fields['eps']!r} and esc_model.safetensors was saved with "
                      f"{eps}: the two files are from different saves")
    esc = attach(model, **fields)
    try:
        if (esc.plan.modules, esc.plan.hidden) != (saved.get("modules"), saved.get("hidden")):
            raise Refused(f"{source}: saved for {saved.get('modules')} layers of width "
                          f"{saved.get('hidden')}, this model has {esc.plan.modules} of width "
                          f"{esc.plan.hidden}")
        wanted = {f"esc.{name}": p for name, p in esc.named_parameters()}
        if set(tensors) != set(wanted):
            raise Refused(f"{source}: tensors {sorted(tensors)} do not match {sorted(wanted)}")
        for name, parameter in wanted.items():
            tensor = tensors[name]
            if tensor.shape != parameter.shape or not tensor.is_floating_point():
                raise Refused(f"{source}: {name} has shape {tuple(tensor.shape)} and type {tensor.dtype}; "
                              f"expected {tuple(parameter.shape)} in floating point")
            # Checked after the conversion: 1e300 is finite in a float64 file and inf in the parameter.
            tensor = tensor.to(parameter.device, parameter.dtype)
            if not bool(torch.isfinite(tensor).all()):
                raise Refused(f"{source}: {name} has non-finite values in {parameter.dtype}")
            with torch.no_grad():
                parameter.copy_(tensor)
    except Refused:
        esc.remove()
        raise
    return esc


# ---- the diagnostic -------------------------------------------------------------------------

def diagnose(model: torch.nn.Module, esc: EmbeddingSkip, examples: Sequence[Mapping],
             loss_fn: Callable, *, identity_examples: int = 2) -> dict[str, Any]:
    """Measure, without training, what each layer would gain from the shortcut.

    ``loss_fn(model, example)`` returns ``(loss, tokens)`` like
    ``gen81_train.make_loss_fns``'s training loss. For every example this
    takes one backward and reads the gradient of the mean token loss with
    respect to each ``alpha`` (averaged over examples by token count), and one
    probe of the stream entering each layer:

    * ``grad``: the loss change per unit of ``alpha`` (first order).
    * ``stream_rms``: the stream's RMS. The normalized embedding has RMS 1,
      so ``alpha = stream_rms`` is a shortcut as large as the stream.
    * ``sensitivity = grad * stream_rms``: the loss change per stream-sized
      shortcut, which is what makes layers comparable.
    * ``cosine``: how much of the embedding direction the stream still holds.

    At zero-init it first proves the identity on ``identity_examples``
    examples: the loss with the hooks must equal the loss without them
    exactly. No ``.grad`` of the model or of the ESC is written.
    """
    if not examples:
        raise Refused("no examples to diagnose")
    parameters = {name: p for name, p in esc.named_parameters() if p.requires_grad}
    if "alpha" not in parameters:
        raise Refused("alpha does not require gradients; nothing to measure")
    zero = esc.is_zero()
    identity = None
    if zero:
        checked = list(examples[:max(int(identity_examples), 0)])
        for position, example in enumerate(checked):
            with torch.no_grad():
                attached, _ = loss_fn(model, example)
                with esc.disabled():
                    bare, _ = loss_fn(model, example)
            if not torch.equal(attached, bare):
                raise Refused(
                    f"example {position}: the zero-init loss {float(attached)!r} differs from "
                    f"the base model's {float(bare)!r}. A forward that is not deterministic "
                    "(dropout in train mode) also causes this; run in eval mode")
        # Nothing checked is nothing proven: no claim, as for a trained ESC.
        identity = {"examples": len(checked), "equal": True} if checked else None
    # Summed on the CPU: Metal (MPS) has no float64.
    sums = {name: torch.zeros(p.shape, dtype=torch.float64) for name, p in parameters.items()}
    probe: dict[int, dict[str, Any]] = {}
    tokens = 0.0
    loss_sum = 0.0
    for position, example in enumerate(examples):
        with esc.probing(probe):
            loss, count = loss_fn(model, example)
        count = float(count)
        if not torch.isfinite(loss) or not count > 0:
            raise Refused(f"example {position}: loss {float(loss.detach())!r} over {count:g} tokens")
        grads = torch.autograd.grad(loss, list(parameters.values()), allow_unused=True)
        for name, grad in zip(parameters, grads):
            if grad is not None:
                sums[name] += grad.detach().cpu().double() * count
        tokens += count
        loss_sum += float(loss.detach()) * count
    grads = {name: total / tokens for name, total in sums.items()}
    if not all(bool(torch.isfinite(g).all()) for g in grads.values()):
        raise Refused("a gradient is not finite")
    layers = []
    for index in range(1, esc.plan.modules):
        slot = probe.get(index)
        if slot is None:
            raise Refused(f"layer {index} never ran; is {esc.layers_path!r} the layer list the "
                          "model uses?")
        rms = (slot["rms"] / slot["calls"]).cpu().double()
        cosine = (slot["cosine"] / slot["calls"]).cpu().double()
        grad = grads["alpha"][index - 1]
        layers.append({
            "layer": index, "calls_per_example": slot["calls"] / len(examples),
            "grad": grad.tolist(), "stream_rms": rms.tolist(), "cosine": cosine.tolist(),
            "sensitivity": (grad * rms).tolist(),
        })
    ranking = sorted(layers, key=lambda row: (-max(abs(s) for s in row["sensitivity"]),
                                              row["layer"]))
    return {
        "schema": DIAGNOSTIC_SCHEMA, "zero_init": zero, "identity": identity,
        "examples": len(examples), "tokens": tokens, "loss": loss_sum / tokens,
        "plan": esc.plan.summary(), "layers": layers,
        "ranking": [row["layer"] for row in ranking],
        "embedding_scale_grad": (grads["scale_delta"].tolist()
                                 if "scale_delta" in grads else None),
        "norm_gain_grad_max_abs": (float(grads["gain_delta"].abs().max())
                                   if "gain_delta" in grads else None),
    }


# ---- command line ---------------------------------------------------------------------------

def cmd_plan(args) -> int:
    try:
        config = json.loads(Path(args.config).read_text())
    except ValueError as error:
        raise Refused(f"{args.config}: not JSON: {error}") from error
    if not isinstance(config, dict):
        raise Refused(f"{args.config}: not a JSON object")
    plan = plan_from_config(config, embedding_scale=args.embedding_scale)
    print(json.dumps(plan.summary(), indent=2))
    return 0


def cmd_diagnose(args) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import gen81_train

    dtype = getattr(torch, args.dtype, None)
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise Refused(f"--dtype {args.dtype} is not a floating-point type of torch")
    source = Path(args.model)
    rows = gen81_train.read_jsonl(Path(args.corpus))
    if args.max_examples <= 0:
        raise Refused(f"--max-examples must be above 0, got {args.max_examples}")
    model = gen81_train.load_model(source, dtype=args.dtype, nf4=False, device=args.device,
                                   grad_checkpoint=False)
    model.requires_grad_(False)
    model.eval()
    examples = gen81_train.encode_rows(gen81_train._tokenizer(source), rows[:args.max_examples],
                                       args.seq_len)
    device = gen81_train._device_of(model)
    prepared = [{**example, "weight": 1.0, "contrast_coeff": 0.0,
                 "tensors": gen81_train._example_tensors(example, device)}
                for example in examples]
    train_loss, _score = gen81_train.make_loss_fns(device)
    esc = attach(model, layers=args.layers, embedding=args.embedding, streams=args.streams,
                 embedding_scale=args.embedding_scale)
    receipt = diagnose(model, esc, prepared, train_loss)
    receipt["model"] = str(source)
    receipt["corpus"] = str(args.corpus)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    _replace(out, lambda tmp: tmp.write_text(json.dumps(receipt, indent=2) + "\n"))
    print(json.dumps({"written": str(out), "loss": receipt["loss"],
                      "ranking": receipt["ranking"][:8]}))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--no-embedding-scale", dest="embedding_scale", action="store_false",
                        help="leave out the learned scale on the first layer's input")

    p = sub.add_parser("plan", parents=[shared], help="what ESC adds, from config.json alone")
    p.add_argument("--config", required=True)

    d = sub.add_parser("diagnose", parents=[shared],
                       help="per-layer gradient of a zero-init ESC on a corpus")
    d.add_argument("--model", required=True, help="checkpoint directory")
    d.add_argument("--corpus", required=True, help="rows as gen81_train reads them")
    d.add_argument("--out", required=True, help="the receipt to write")
    d.add_argument("--layers", help="dotted path of the layer list, when not a standard one")
    d.add_argument("--embedding", help="dotted path of the token embedding, when it is not the "
                                       "model's get_input_embeddings()")
    d.add_argument("--streams", type=int, help="residual streams (default: the config's hc_count)")
    d.add_argument("--max-examples", type=int, default=64)
    d.add_argument("--seq-len", type=int, default=2048)
    d.add_argument("--dtype", default="bfloat16")
    d.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    args = ap.parse_args(argv)
    try:
        return cmd_plan(args) if args.command == "plan" else cmd_diagnose(args)
    except (Refused, OSError, ValueError) as error:
        print(json.dumps({"refused": str(error)}))
        return REFUSE


if __name__ == "__main__":
    raise SystemExit(main())
