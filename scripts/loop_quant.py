#!/usr/bin/env python3
"""Quantization rules for looped models, and a check that the imatrix saw the loops.

A looped model runs one block of layers several times per token on the same
weights, so an error in that block is fed back in on every pass.

The protected set comes from NVIDIA's published Dory2.0 4B NVFP4 allocation
(``searched-3p5gb``, WB #322). Its search did NOT protect the whole block.
Share of tensors kept at 8 bits or more, by block:

    projection     input   recurrent   output
    q_proj          1/8      13/14       5/7
    o_proj          1/2       3/3        0/1
    out_proj        3/6       8/11       4/6
    up_proj         0/6       5/10       1/7
    k_proj          2/8       5/14       0/7
    v_proj          1/8       3/14       1/7
    down_proj       0/6       2/10       0/7

So ``protection`` covers the query and output projections inside the loop, plus
the small tensors that steer it, and leaves the rest to the planner. GLM-5.4
(``model_type: glm_loop``) counts as one: its config names the regions, and its
own quantization_config keeps the indexer norms, the router bias and the damp
gates out of MXFP8. See
``docs/looped-models.md`` for how well this matches NVIDIA's choices.

    loop_quant.py --config config.json --imatrix model.imatrix.gguf
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Protected tensors get this type: 8.5 bits per weight, in rco_recipe's
# sixteenth-bit units.
FLOOR_TYPE, FLOOR_UNITS = "Q8_0", 136

_LAYER = re.compile(r"(?:^|\.)(?:blk|layers)\.(\d+)\.")
# llama.cpp names first, then Hugging Face names. Digits matter: GLM-5.4 ships
# loop_region_gate_1_0 (zai-org/GLM-5.4, model.safetensors.index.json).
_CONTROL = re.compile(
    r"(?:^|\.)(?:loop_[a-z0-9_]+|state_update|state_alpha)\."
    r"|\.(?:loop_conditioning|loop_conditioner|loop_seam|state_update)\.")
# Tensors the official GLM-5.4 quantization_config keeps out of MXFP8: the DSA
# indexer's norm and projection (``indexer.proj`` in GGUF), and the noaux_tc
# router with its bias.
_FP32_STEERING = re.compile(
    r"\.indexer\.(?:k_norm|weights_proj|proj)(?:\.|$)"
    r"|\.gate\.(?:weight|e_score_correction_bias)(?:\.|$)")
# MLA splits the query projection in two: q_a_proj and q_b_proj. The indexer has
# an attn_q_b of its own in GGUF, which is not the layer's query.
_QUERY_OR_OUTPUT = re.compile(
    r"(?<!\.indexer)\.(?:attn_q(?:_[ab])?|attn_output|ssm_out"
    r"|(?:mixer|self_attn|linear_attn)\.(?:q_(?:[ab]_)?proj|o_proj|out_proj))\.weight$")


@dataclass(frozen=True)
class LoopLayout:
    """Where the looped block sits in the file's layer numbering."""

    input_layers: int
    recurrent_layers: int
    output_layers: int
    loops: int
    mtp_layers: int = 0  # stored after the output layers

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> LoopLayout:
        text = config.get("text_config", config)
        if text.get("model_type") in ("glm_loop", "glm_loop_text"):
            return cls.from_glm_loop(text)
        values = []
        for key, least in (("n_input_layers", 0), ("n_recurrent_layers", 1),
                           ("n_output_layers", 0), ("n_recurrent_loops", 1)):
            value = config.get(key)
            if type(value) is not int:
                raise ValueError(f"config needs an integer {key}, got {value!r}")
            if value < least:
                raise ValueError(f"{key} must be at least {least}, got {value}")
            values.append(value)
        return cls(*values)

    @classmethod
    def from_glm_loop(cls, text: Mapping[str, Any]) -> LoopLayout:
        """``glm_loop``: a prelude and a coda around ``cycles`` passes over the loop."""
        regions = {}
        for key in ("loop_prelude_layers", "loop_layers", "loop_cycles", "loop_coda_layers"):
            value = text.get(key)
            if type(value) is not int or value < 1:
                raise ValueError(f"glm_loop config needs a positive integer {key}, got {value!r}")
            regions[key] = value
        physical = text.get("num_hidden_layers")
        shared = regions["loop_prelude_layers"] + regions["loop_layers"] + regions["loop_coda_layers"]
        if type(physical) is int and physical != shared:
            raise ValueError(f"loop regions add up to {shared}, num_hidden_layers is {physical}")
        mtp = text.get("num_nextn_predict_layers", 0)
        if type(mtp) is not int or mtp < 0:
            raise ValueError(f"num_nextn_predict_layers must be an integer >= 0, got {mtp!r}")
        return cls(regions["loop_prelude_layers"], regions["loop_layers"],
                   regions["loop_coda_layers"], regions["loop_cycles"], mtp)

    @property
    def recurrent(self) -> range:
        return range(self.input_layers, self.input_layers + self.recurrent_layers)

    def layer(self, name: str) -> int | None:
        match = _LAYER.search(name)
        if match is None:
            return None
        layer = int(match[1])
        if layer >= self.recurrent.stop + self.output_layers + self.mtp_layers:
            raise ValueError(f"{name}: layer {layer} is outside this layout")
        return layer

    def block(self, name: str) -> str | None:
        layer = self.layer(name)
        if layer is None:
            return None
        if layer in self.recurrent:
            return "recurrent"
        if layer >= self.recurrent.stop + self.output_layers:
            return None  # an MTP layer: stored after the trunk, not run with it
        return "input" if layer < self.input_layers else "output"


def protection(name: str, layout: LoopLayout) -> str | None:
    """``control``, ``recurrent``, or None when the planner may choose freely."""
    if _CONTROL.search(name) or _FP32_STEERING.search(name):
        return "control"
    if layout.block(name) == "recurrent" and _QUERY_OR_OUTPUT.search(name):
        return "recurrent"
    return None


def load_imatrix_counts(path: str | Path, gguf_py: str | None = None) -> dict[str, float]:
    """{tensor name: activation count} from a GGUF imatrix."""
    from quantize_gsq_rco import import_gguf
    suffix = ".counts"
    counts = {t.name[:-len(suffix)]: float(t.data.max())
              for t in import_gguf(gguf_py).GGUFReader(str(path)).tensors
              if t.name.endswith(suffix)}
    if not counts:
        raise ValueError(f"{path}: no imatrix counts")
    return counts


def imatrix_problems(counts: Mapping[str, float], layout: LoopLayout, *,
                     passes: float | None = None, tolerance: float = 0.02) -> list[str]:
    """Reasons this imatrix does not describe the loops. Empty means usable.

    A shared tensor is counted once per pass, so its count divided by a
    non-looped tensor's count is the depth the calibration ran at. An imatrix
    collected at one loop looks normal but has never seen the later passes.
    ``passes`` is the token-weighted average depth when runs at several loop
    counts were combined; it defaults to full depth.
    """
    expected = layout.loops if passes is None else passes
    # Experts see only the tokens routed to them, and control tensors do not run
    # once per token, so neither can be compared. GLM-5.4's indexer runs in the
    # first cycle only: later cycles reuse the tokens it picked.
    usable = {n: c for n, c in counts.items()
              if "_exps" not in n and ".indexer." not in n
              and protection(n, layout) != "control"}
    outside = [c for n, c in usable.items() if layout.block(n) in ("input", "output")]
    inside = {n: c for n, c in usable.items() if layout.block(n) == "recurrent"}
    problems = []
    missing = sorted(set(layout.recurrent) - {layout.layer(n) for n in inside})
    if missing:
        problems.append(f"no imatrix data for recurrent layers {missing}")
    reference = statistics.median(outside) if outside else 0
    if reference <= 0:
        problems.append("no imatrix data outside the recurrent block to compare with")
        return problems
    wrong = {n: c / reference for n, c in inside.items()
             if abs(c / reference - expected) > tolerance * expected}
    if wrong:
        name = min(wrong)
        problems.append(f"{len(wrong)} of {len(inside)} recurrent tensors have the wrong depth: "
                        f"{name} saw {wrong[name]:.2f} passes per token, expected {expected:.2f}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check that an imatrix was collected at full loop depth")
    ap.add_argument("--config", type=Path, required=True, help="the looped model's config.json")
    ap.add_argument("--imatrix", type=Path, required=True)
    ap.add_argument("--passes", type=float,
                    help="average loops per token when several loop counts were combined")
    ap.add_argument("--gguf-py", help="path to llama.cpp's gguf-py")
    args = ap.parse_args(argv)
    layout = LoopLayout.from_config(json.loads(args.config.read_text()))
    problems = imatrix_problems(load_imatrix_counts(args.imatrix, args.gguf_py), layout,
                                passes=args.passes)
    print("\n".join(problems) or "imatrix depth matches the model")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
