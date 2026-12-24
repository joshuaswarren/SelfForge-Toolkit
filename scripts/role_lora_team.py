#!/usr/bin/env python3
"""Role-LoRA team recipe: four specialist adapters over one shared local base (WB #316).

First engineering milestone for the OpenTeam transfer (arXiv:2612.31619, UT
Austin GInCo Lab).  OpenTeam scales teams of small open-weight agents and
shows in S5.2/D.3 that role structure helps (34.9% -> 37.0% on pandoc with
the four-role DeLM opening) but leaves post-training for teams as future
work: "We deliberately keep OpenTeam minimal ... easy to use it as a testbed
for custom post-trained models."  This module is that testbed's training
half, on our stack:

  - Four roles -- planner / coder / reviewer / verifier -- the same four-role
    opening OpenTeam starts its teams with.  One role adapter per role over a
    SHARED base model; nothing is duplicated per role.
  - Role data: deterministic slicing of an OptBench corpus (v5h and Apple
    both load the same row shape) into role views plus a generalist mix, so
    the "team of specialists vs one generalist" comparison trains on
    identical facts and differs only in the role framing.  This mirrors the
    paper's honest finding that roles are largely framing: the slices exist
    so each adapter's gradient budget concentrates on its role's phrasing of
    the same underlying tasks.
  - Training: a minimal additive LoRA (W0 x + (alpha/r) B (A x)) whose B and
    A train under the repo's Kahan error-compensated pure-BF16 AdamW
    (scripts/kahan_bf16_adamw.py, Workbook #320).  BF16 parameters are
    required -- the optimizer's whole contract is 6 bytes/parameter of
    persistent state; fp32 parameters are refused.
  - Hot-swap: adapters attach and detach in place.  In-process evaluation
    swaps adapters on the loaded base (a bit-exact base round trip is
    asserted by the suite); llama-server swaps through ``/lora-adapters``
    and every swap failure is a hard stop, because a row must never be
    answered by the wrong role silently.

Darkhorse wiring is documented in docs/openteam-role-loras.md: darkhorse
routes requests by role already (router / assistant / coder / vision / stt /
tts / embeddings, signed per-tier manifest in darkhorse-models.json), so a
crew lane pins its role adapter either at server launch (one isolated server
per role, safest under concurrency) or per dispatch on a shared server via
the runtime swap endpoint (one base resident in memory -- the memory win).

Everything here is stdlib + torch.  Refusals exit 44.  Substitution notes vs
the paper, all deliberate: OpenTeam's harness coordinates prompt-level roles
and ships no role training data, so the role views are OUR construction from
the OptBench corpora; OpenTeam serves Qwen3.8-27B through vLLM while we
target llama.cpp adapters for the Apple fleet; the paper's two-dimensional
scaling (parallel agents, sequential replacement) is out of scope here --
adapters swap, agents do not.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import sys
import urllib.request
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kahan_bf16_adamw import KahanBF16AdamW  # noqa: E402

SCHEMA = "selfforge-role-lora-team/1"
ROLES = ("planner", "coder", "reviewer", "verifier")
SWAP_ENDPOINT = "/lora-adapters"
SAMPLING = {"temperature": 0}  # greedy: llama-server samples at 0.8 unless told otherwise
HTTP_ERRORS = (OSError, ValueError, http.client.HTTPException)  # refused, timed out, cut short, not JSON

ROLE_OPENINGS = {
    "planner": "You are the planner of an agent team. Decompose the task, set interfaces, sequence the work.",
    "coder": "You are a coder of an agent team. Own one module in depth; write the implementation.",
    "reviewer": "You are the reviewer of an agent team. Audit coverage and diffs; report bugs to owners, do not edit their files.",
    "verifier": "You are the verifier of an agent team. Run parity and tolerance gates; return a verdict with evidence.",
}


class Refused(Exception):
    """Fail-closed: the caller asked for something the contract cannot honour."""


def _digest(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


# ---------------------------------------------------------------- slicing --
_MATCH_FIELDS = ("family", "section", "category", "tier", "title", "task_id", "domain")
_SOLUTION_FIELDS = ("solution", "response", "answer", "ref_impl", "completion")
_PROMPT_FIELDS = ("prompt", "problem", "question", "task", "instruction")

_PLANNER = ("plan", "decompos", "schedul", "route", "order", "budget")
_VERIFIER = ("verif", "parity", "tolerance", "gate", "check", "confirm", "proof")
_REVIEWER = ("review", "audit", "critique", "diff", "layout", "rework")


def _read_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _probe(row: dict, fields: tuple[str, ...]) -> str:
    for name in fields:
        value = row.get(name)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _route_row(row: dict, mapping: dict[str, str] | None) -> str:
    role = mapping.get(str(row.get("task_id"))) if mapping else None
    if role is not None:
        if role not in ROLES:
            raise Refused(f"mapping assigns unknown role {role!r} to {row.get('task_id')!r}")
        return role
    text = _probe(row, _MATCH_FIELDS).lower()
    if any(word in text for word in _VERIFIER):
        return "verifier"
    if any(word in text for word in _REVIEWER):
        return "reviewer"
    if any(word in text for word in _PLANNER):
        return "planner"
    return "coder"


def slice_roles(rows: list[dict], mapping: dict[str, str] | None = None) -> dict[str, list[dict]]:
    """Assign each row a primary role; deterministic, overrideable, auditable.

    ``mapping`` maps an exact task id to a role and wins over the default
    rules.  Unmapped rows follow the default rules: verification-flavoured
    sections go to the verifier, review-flavoured ones to the reviewer,
    planning-flavoured ones to the planner, everything else to the coder --
    the bulk role, matching OpenTeam's observation that most agents own
    implementation work.  An empty coder slice means the corpus was not
    understood; refuse rather than train on nonsense.
    """
    mapping = mapping or {}
    for task_id, role in mapping.items():
        if role not in ROLES:
            raise Refused(f"mapping assigns unknown role {role!r} to {task_id!r}")
    slices: dict[str, list[dict]] = {role: [] for role in ROLES}
    for row in rows:
        slices[_route_row(row, mapping)].append(row)
    if not slices["coder"]:
        raise Refused("the default rules left the coder slice empty; pass an explicit mapping")
    return slices

# ------------------------------------------------------------- role data --
def role_for_row(row: dict, mapping: dict[str, str] | None = None) -> str:
    """One row's role, same rules as :func:`slice_roles` (kept in lockstep)."""
    return _route_row(row, mapping)


def build_messages(role: str, row: dict) -> dict:
    """One gen5-compatible SFT row: role opening, the task, the reference answer."""
    if role not in ROLES:
        raise Refused(f"unknown role {role!r}")
    prompt = _probe(row, _PROMPT_FIELDS)
    solution = _probe(row, _SOLUTION_FIELDS)
    if not prompt or not solution:
        raise Refused(f"row {row.get('task_id')!r} lacks a prompt/solution pair the role view can render")
    return {
        "messages": [
            {"role": "system", "content": ROLE_OPENINGS[role]},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": solution},
        ],
        "role": role,
        "task_id": row.get("task_id"),
        "source": SCHEMA,
    }


def build_datasets(rows: list[dict], out: Path, mapping: dict[str, str] | None = None) -> Path:
    """Write the four role views plus the generalist mix into ``out/sft``.

    The generalist sees every row under every role opening is deliberately NOT
    done -- the generalist gets each row once with its sliced role's opening,
    which is exactly what a single agent would face.  A manifest records the
    counts and the corpus digest so the team-vs-generalist comparison can
    prove both sides trained on the same facts.
    """
    if out.exists():
        raise Refused(f"{out} exists already")
    # Render first: a row that cannot be rendered must not leave half a dataset behind.
    views = {role: [build_messages(role, row) for row in part]
             for role, part in slice_roles(rows, mapping).items()}
    sft = out / "sft"
    sft.mkdir(parents=True)
    corpus_digest = _digest(rows)
    counts: dict[str, int] = {}
    generalist: list[dict] = []
    for role, rendered in views.items():
        generalist.extend(rendered)
        counts[role] = len(rendered)
        (sft / f"role-{role}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rendered))
    (sft / "generalist.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in generalist))
    manifest = {"schema": SCHEMA, "kind": "role-datasets", "corpus_sha256": corpus_digest,
                "counts": counts, "generalist": len(generalist), "rows_total": len(rows)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return out


# ----------------------------------------------------------- the adapter --
class LoRALinear(nn.Module):
    """W0 x + enabled * (alpha/r) * B (A x).  ``enabled=False`` is the base, exactly."""

    def __init__(self, inner: nn.Linear, r: int, alpha: float):
        super().__init__()
        if not isinstance(inner, nn.Linear):
            raise Refused("LoRA wraps nn.Linear layers only")
        self.inner = inner
        self.r, self.alpha = int(r), float(alpha)
        out_f, in_f = inner.out_features, inner.in_features
        if inner.weight.dtype != torch.bfloat16:
            raise Refused("the base must be BF16 for the Kahan pure-BF16 contract")
        # B zero keeps the delta (and the base behaviour) exact at init; A must be
        # non-zero or both gradients are identically zero and nothing can train.
        self.A = nn.Parameter(torch.empty(r, in_f, dtype=torch.bfloat16))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(out_f, r, dtype=torch.bfloat16))
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.inner(x)
        if not self.enabled:
            return y
        scale = self.alpha / self.r
        return y + scale * torch.nn.functional.linear(
            torch.nn.functional.linear(x, self.A), self.B)

    def detach_base(self) -> None:
        """Return to the base computation, structurally, not by lucky arithmetic."""
        self.enabled = False
        with torch.no_grad():
            self.A.zero_()
            self.B.zero_()


def wrap_linears(root: nn.Module, r: int, alpha: float, skip: tuple[str, ...] = ("embed", "head")) -> list[LoRALinear]:
    """Wrap every non-embedding Linear of a BF16 module in place. Returns the wrappers."""
    wrapped: list[LoRALinear] = []
    for name, module in list(root.named_modules()):
        if isinstance(module, nn.Linear) and not any(part in name for part in skip):
            wrapper = LoRALinear(module, r, alpha)
            parent_attr = name.split(".")[-1] if "." in name else name
            parent = root.get_submodule(name.rsplit(".", 1)[0]) if "." in name else root
            setattr(parent, parent_attr, wrapper)
            wrapped.append(wrapper)
    if not wrapped:
        raise Refused("no Linear layers were found to wrap")
    return wrapped


def _adapter_tensors(wrapped: list[LoRALinear]) -> dict[str, torch.Tensor]:
    flat: dict[str, torch.Tensor] = {}
    for index, wrapper in enumerate(wrapped):
        flat[f"A.{index}"] = wrapper.A.detach()
        flat[f"B.{index}"] = wrapper.B.detach()
    return flat


def save_adapter(out: Path, wrapped: list[LoRALinear], meta: dict) -> Path:
    """Write adapter tensors + config + receipt. Refuses to overwrite."""
    if out.exists():
        raise Refused(f"{out} exists already")
    out.mkdir(parents=True)
    try:
        from safetensors.torch import save_file
        save_file(_adapter_tensors(wrapped), str(out / "adapter_model.safetensors"))
    except ImportError as exc:  # pragma: no cover - environment guard
        raise Refused("safetensors is required to write adapters") from exc
    config = {"schema": SCHEMA, "r": wrapped[0].r, "alpha": wrapped[0].alpha,
              "layers": len(wrapped), **meta}
    (out / "adapter_config.json").write_text(json.dumps(config, indent=1) + "\n")
    return out


def train_role(base: nn.Module, rows: list[dict], out: Path, featurize, r: int = 16,
               alpha: float = 32.0, epochs: int = 3, lr: float = 1e-3) -> dict:
    """Train one role adapter on ``rows`` under KahanBF16AdamW and save it.

    ``featurize(row) -> (x, y)`` renders one dataset row into an input/target
    pair for ``base``; the default loss is MSE on the forward pass.  For real
    causal-LM SFT use scripts/train_qlora.py (which accepts the ``messages``
    rows this module writes) with this repo's Kahan optimizer; this trainer
    is the recipe skeleton that pins the pure-BF16 Kahan contract on the
    adapter math itself.
    """
    if not rows:
        raise Refused("an empty role slice would train nothing")
    wrapped = wrap_linears(base, r, alpha)
    params = [p for wrapper in wrapped for p in (wrapper.A, wrapper.B)]
    optimizer = KahanBF16AdamW(params, lr=lr)
    receipt = []
    base.train()
    for epoch in range(epochs):
        for row in rows:
            x, y = featurize(row)
            optimizer.zero_grad()
            loss = ((base(x) - y) ** 2).mean()
            loss.backward()
            optimizer.step()
            comp = sum(float(state["compensation"].norm()) for state in optimizer.state.values())
            receipt.append({"epoch": epoch, "task_id": row.get("task_id"),
                            "loss": float(loss.detach()), "kahan_comp_norm": comp})
    role = out.name.removeprefix("role-")
    meta = {"role": role, "optimizer": "kahan-bf16-adamw", "epochs": epochs, "lr": lr,
            "rows": len(rows), "rows_sha256": _digest(rows), "steps": len(receipt),
            "final_loss": receipt[-1]["loss"] if receipt else None}
    save_adapter(out, wrapped, meta)
    with open(out / "train_receipt.jsonl", "w") as fh:
        for row in receipt:
            fh.write(json.dumps(row) + "\n")
    return meta

# -------------------------------------------------------------- hot swap --
class AdapterHost:
    """In-process hot-swap: one loaded base, adapters attached and detached in place.

    Detaching is structural (the delta term is skipped, its parameters zeroed),
    so the base round trip is exact rather than approximately exact -- the
    suite asserts bit equality on base outputs after a swap away.
    """

    def __init__(self, wrapped: list[LoRALinear]):
        self.wrapped = wrapped
        self.current: str | None = None
        self._source: Path | None = None

    def attach(self, role: str, adapter_dir: Path) -> None:
        if role == self.current and adapter_dir == self._source:
            return  # already attached; a redundant swap is not performed
        try:
            from safetensors import SafetensorError
            from safetensors.torch import load_file
        except ImportError as exc:  # pragma: no cover - environment guard
            raise Refused("safetensors is required to load adapters") from exc
        try:
            tensors = load_file(str(adapter_dir / "adapter_model.safetensors"))
        except (SafetensorError, OSError) as exc:
            raise Refused(f"cannot load adapter {adapter_dir}: {exc}") from exc
        if len(tensors) != 2 * len(self.wrapped):
            raise Refused(f"adapter {adapter_dir} has {len(tensors) / 2:g} layers, host has {len(self.wrapped)}")
        # Check every layer before changing one: a refused adapter must not stay half attached.
        for index, wrapper in enumerate(self.wrapped):
            for name, target in ((f"A.{index}", wrapper.A), (f"B.{index}", wrapper.B)):
                if name not in tensors or tensors[name].shape != target.shape:
                    raise Refused(f"adapter {adapter_dir} layer {index} does not match the wrapped base")
        self.detach()
        with torch.no_grad():
            for index, wrapper in enumerate(self.wrapped):
                wrapper.A.copy_(tensors[f"A.{index}"])
                wrapper.B.copy_(tensors[f"B.{index}"])
                wrapper.enabled = True
        self.current, self._source = role, adapter_dir

    def detach(self) -> None:
        if self.current is None:
            return
        for wrapper in self.wrapped:
            wrapper.detach_base()
        self.current = None


class EndpointSwapper:
    """llama-server ``/lora-adapters`` swap client.  Every failure is a hard stop.

    An adapter's name is its file stem: ``--lora runs/planner.gguf`` is ``planner``.
    """

    def __init__(self, endpoint: str, timeout: float = 30.0):
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout
        self.current: str | None = None
        self._known = False  # a new server starts with every adapter on, and a lost reply may still have swapped

    def _call(self, method: str, payload: list | None = None) -> dict | list:
        request = urllib.request.Request(
            self.endpoint + SWAP_ENDPOINT,
            data=None if payload is None else json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"}, method=method)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read() or b"{}")
        except HTTP_ERRORS as exc:
            raise Refused(f"swap {method} to {self.endpoint}{SWAP_ENDPOINT} failed: {exc}") from exc
        if isinstance(body, dict) and str(body.get("success", True)).lower() == "false":
            raise Refused(f"server refused the swap: {body}")
        return body

    def _adapter_id(self, name: str) -> int:
        try:
            ids = [entry["id"] for entry in self._call("GET") if Path(entry["path"]).stem == name]
        except (KeyError, TypeError) as exc:
            raise Refused(f"{self.endpoint}{SWAP_ENDPOINT} sent no usable adapter list: {exc!r}") from exc
        if len(ids) != 1:
            raise Refused(f"server has {len(ids)} adapters named {name!r}, need exactly one")
        return ids[0]

    def attach(self, role: str, adapter_name: str | None) -> None:
        if self._known and adapter_name == self.current:
            return
        self.current, self._known = None, False
        self._call("POST", [] if adapter_name is None else
                   [{"id": self._adapter_id(adapter_name), "scale": 1.0}])
        self.current, self._known = adapter_name, True


def run_team(endpoint: str, adapters: dict[str, str], rows: list[dict],
             mapping: dict[str, str] | None = None, generalist: str | None = None,
             timeout: float = 120.0) -> dict:
    """Evaluate rows through a role-swapping endpoint and return the run receipt.

    ``adapters`` maps role -> llama-server adapter name (the file stem of its
    ``--lora`` GGUF); ``generalist`` names the adapter
    used for every row when the caller wants the single-generalist arm of the
    comparison.  Each row records which adapter was attached at call time and
    whether the row triggered a swap, so the receipt is a provenance ledger,
    not just scores.

    A row needs a prompt field: the row itself is no substitute, because it
    carries the reference answer.  Every request is greedy (``SAMPLING``), so
    two arms differ by their adapters and not by the draw.
    """
    if generalist is not None:
        adapters = {**{role: generalist for role in ROLES}, "generalist": generalist}
    missing = [role for role in ROLES if role not in adapters]
    if missing:
        raise Refused(f"no adapter registered for role(s): {', '.join(missing)}")
    if not rows:
        raise Refused("no rows to evaluate")
    roles = [role_for_row(row, mapping) for row in rows]  # refuse a bad mapping before the first dispatch
    prompts = [_probe(row, _PROMPT_FIELDS) for row in rows]
    blank = [str(row.get("task_id")) for row, prompt in zip(rows, prompts, strict=True) if not prompt]
    if blank:
        raise Refused(f"{len(blank)} row(s) have no prompt in {', '.join(_PROMPT_FIELDS)}: "
                      f"{', '.join(blank[:5])}. Sending the row itself would show the model its answer")
    swapper = EndpointSwapper(endpoint, timeout=timeout)
    ledger, swaps = [], 0
    for row, role, prompt in zip(rows, roles, prompts, strict=True):
        want = adapters["generalist" if generalist is not None else role]
        swapped = want != swapper.current
        if swapped:
            swapper.attach(role if generalist is None else "generalist", want)
            swaps += 1
        request = urllib.request.Request(
            endpoint.rstrip("/") + "/v1/chat/completions",
            data=json.dumps({"messages": [
                {"role": "system", "content": ROLE_OPENINGS[role]},
                {"role": "user", "content": prompt},
            ], **SAMPLING}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                answer = json.loads(response.read())
        except HTTP_ERRORS as exc:
            raise Refused(f"completion for {row.get('task_id')!r} failed: {exc}") from exc
        try:
            text = answer["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            text = None
        if not isinstance(text, str):  # an error body is not an empty answer
            raise Refused(f"completion for {row.get('task_id')!r} has no text: {str(answer)[:200]}")
        ledger.append({"task_id": row.get("task_id"), "role": role, "adapter": want,
                       "swapped": swapped, "text": text})
    return {"schema": SCHEMA, "kind": "team-run", "rows": ledger, "swaps": swaps,
            "endpoint": endpoint, "adapters": {**adapters}, "sampling": {**SAMPLING}}


# -------------------------------------------------------------------- cli --
def _adapter_specs(specs: list[str], allowed: tuple[str, ...]) -> dict[str, str]:
    adapters: dict[str, str] = {}
    for spec in specs:
        role, _, name = spec.partition("=")
        if role not in allowed or not name:
            raise Refused(f"adapter {spec!r} is not role=NAME with a role from {', '.join(allowed)}")
        if role in adapters:
            raise Refused(f"adapter role {role!r} is given twice")
        adapters[role] = name
    return adapters


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="slice a corpus into role datasets")
    build.add_argument("--corpus", type=Path, required=True, help="jsonl of OptBench rows")
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--map", type=Path, default=None, help="json: task id -> role overrides")

    swap = sub.add_parser("swap-check", help="verify every adapter attaches and detaches on a live server")
    swap.add_argument("--endpoint", required=True)
    swap.add_argument("--adapters", nargs="+", required=True, help="role=NAME, NAME = file stem of its --lora GGUF")

    run = sub.add_parser("run", help="evaluate rows through the role-swapping endpoint")
    run.add_argument("--endpoint", required=True)
    run.add_argument("--rows", type=Path, required=True)
    run.add_argument("--adapters", nargs="+", required=True)
    run.add_argument("--map", type=Path, default=None)
    run.add_argument("--generalist", default=None, help="use one adapter for every row")
    run.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            rows = _read_jsonl(args.corpus)
            mapping = json.loads(args.map.read_text()) if args.map else None
            out = build_datasets(rows, args.out, mapping)
            print(json.dumps(json.loads((out / "manifest.json").read_text())))
        elif args.command == "swap-check":
            swapper = EndpointSwapper(args.endpoint)
            adapters = _adapter_specs(args.adapters, ROLES)
            for role, name in adapters.items():
                swapper.attach(role, name)
                swapper.attach(role, None)
            print(json.dumps({"checked": list(adapters)}))
        elif args.command == "run":
            if args.out.exists():  # before the run, not after it
                raise Refused(f"{args.out} exists already")
            rows = _read_jsonl(args.rows)
            adapters = _adapter_specs(args.adapters, (*ROLES, "generalist"))
            mapping = json.loads(args.map.read_text()) if args.map else None
            result = run_team(args.endpoint, adapters, rows, mapping, generalist=args.generalist)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, indent=1) + "\n")
            print(json.dumps({"rows": len(result["rows"]), "swaps": result["swaps"], "out": str(args.out)}))
    except Refused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 44
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
