#!/usr/bin/env python3
"""Gen-7 pipeline config dry-run -- CPU only, no GPU, no downloads.

Loads ``configs/gen7-selfforge-35b.yaml`` and proves every merged piece the
config names actually composes end-to-end before a launch burns H200 hours:

  * dual-branch WSD contract: both cooldown branches fork the SAME
    stable-phase checkpoint with deterministic combine + top_k_train=3;
  * moe_soup (#50): soup_state_dicts on synthetic branch state dicts, then
    soup_and_gate through a stub held-out BPB evaluator -- the gate must
    pass on the winning stub AND refuse on a losing stub (fail-closed);
  * moe_combine (#50): deterministic argsort+scatter forward runs twice and
    returns identical bits, and matches the naive weighted combine;
  * moe_topk_ablate (#50): stub eval where k=4 beats trained k=3 recommends
    4; a losing stub keeps 3;
  * dflash2 recipe (#49): the selfforge-35b preset validates and emits the
    speculators-train yaml dict with tap layers resolved.

Exits 0 when the config validates and every stage smoke is green, 1 when a
check failed, and 2 when the config cannot be read.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dflash2_speculator_recipe as dflash  # noqa: E402
import gen7_qwen4                           # noqa: E402
import gen7_route8                          # noqa: E402
import kernel_gspo                          # noqa: E402
import moe_combine                          # noqa: E402
import moe_soup                             # noqa: E402
import moe_topk_ablate                      # noqa: E402
from strong_rsi import scorecard            # noqa: E402

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "gen7-selfforge-35b.yaml"
REQUIRED_TOP_KEYS = ("schema", "wsd", "moe_soup", "topk_ablation", "dflash2_speculator")


def check(cond: bool, msg: str, failures: list[str]) -> None:
    if not cond:
        failures.append(msg)
    print(("  ok  " if cond else "  FAIL") + " " + msg)


def load_config(path: Path) -> dict:
    try:
        cfg = yaml.safe_load(path.read_text())
    except yaml.YAMLError as err:  # not a ValueError, so every command here would show a traceback
        raise ValueError(f"{path}: not YAML: {err}") from err
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: config must be a mapping")
    return cfg


def validate_seed(seed) -> None:
    """The rollout plans format the seed into text, so None or a list would plan without a word."""
    if type(seed) is not int:
        raise ValueError(f"seed must be a whole number, got {seed!r}")


def _mapping(value) -> dict:
    """A section to look things up in. An empty YAML section is None, and then every check on it fails by name."""
    return value if isinstance(value, dict) else {}


def validate_config(cfg: dict, failures: list[str]) -> None:
    print("[config] structural checks")
    for key in REQUIRED_TOP_KEYS:
        check(key in cfg, f"top-level key {key!r} present", failures)
    for key, validate in (("seed", validate_seed), ("qwen4_lora", gen7_qwen4.validate),
                          ("muse_route8", gen7_route8.validate), ("kernel_gspo", kernel_gspo.validate)):
        try:
            validate(cfg.get(key))
        except (KeyError, TypeError, ValueError) as err:
            check(False, f"{key}: {err}", failures)
        else:
            check(True, f"{key} validates", failures)
    wsd = _mapping(cfg.get("wsd"))
    branches = _mapping(wsd.get("branches"))
    check(set(branches) == {"stage2a_hq", "stage2b_broad"},
          "wsd.branches = {stage2a_hq, stage2b_broad}", failures)
    for name, br in ((name, _mapping(br)) for name, br in branches.items()):
        check(br.get("moe_combine") == "deterministic",
              f"{name}.moe_combine == deterministic", failures)
        check(br.get("top_k_train") == 3, f"{name}.top_k_train == 3", failures)
    check(bool(wsd.get("stable_checkpoint")), "wsd.stable_checkpoint named", failures)
    soup = _mapping(cfg.get("moe_soup"))
    check(soup.get("w_hq") == 0.80, "moe_soup.w_hq == 0.80", failures)
    check(soup.get("gate") == "beats_all_bpb", "moe_soup.gate == beats_all_bpb", failures)
    abl = _mapping(cfg.get("topk_ablation"))
    check(abl.get("trained_k") == 3 and abl.get("candidate_ks") == [4],
          "topk_ablation trained_k=3 candidate_ks=[4]", failures)
    spec = _mapping(cfg.get("dflash2_speculator"))
    check(spec.get("verifier") == "${verifier_out}" or spec.get("verifier") == cfg.get("verifier_out"),
          "dflash2 verifier resolves to the gated soup output", failures)
    check(cfg.get("flagship_repo") == "joshuaswarren/SelfForge-35B",
          "flagship_repo targets joshuaswarren/SelfForge-35B", failures)


def smoke_moe_combine(failures: list[str]) -> None:
    print("[moe_combine] deterministic scatter smoke")
    torch.manual_seed(0)
    n, hidden, k, e = 8, 16, 3, 4
    x = torch.randn(n, hidden)
    ids = torch.randint(0, e, (n, k))
    w = torch.rand(n, k)
    w = w / w.sum(dim=1, keepdim=True)
    experts = [lambda c, s=torch.randn(hidden, hidden): c @ s for _ in range(e)]
    out1 = moe_combine.moe_forward(x, ids, w, experts)
    out2 = moe_combine.moe_forward(x, ids, w, experts)
    check(torch.equal(out1, out2), "forward is bit-identical across calls", failures)
    naive = torch.zeros_like(x)
    for i in range(n):
        for j in range(k):
            naive[i] += w[i, j] * experts[ids[i, j]](x[i:i + 1]).squeeze(0)
    check(torch.allclose(out1, naive, atol=1e-5), "matches naive weighted combine", failures)


def smoke_moe_soup(failures: list[str]) -> None:
    print("[moe_soup] dual-branch soup + BPB gate")
    hq = {"w": torch.tensor([2.0, 4.0]), "b": torch.tensor([1.0])}
    broad = {"w": torch.tensor([4.0, 0.0]), "b": torch.tensor([3.0])}
    soup = moe_soup.soup_state_dicts(hq, broad, 0.80)
    check(torch.allclose(soup["w"], torch.tensor([2.4, 3.2])),
          "soup = 0.8*HQ + 0.2*Broad", failures)

    def stub_eval(state):
        # soup's blended weights score best on both held-out domains
        total = float(state["w"].sum())
        return {"d0": 0.01 * abs(total - 5.6), "d1": 0.01 * abs(total - 5.6)}

    res = moe_soup.soup_and_gate(hq, broad, stub_eval, 0.80)
    check(res.ok, "gate passes when soup beats both branches", failures)

    def losing_eval(state):
        # hq alone wins: soup must be refused
        total = float(state["w"].sum())
        return {"d0": 0.01 * abs(total - 6.0), "d1": 0.01 * abs(total - 6.0)}

    res2 = moe_soup.soup_and_gate(hq, broad, losing_eval, 0.80)
    check(not res2.ok, "gate refuses a soup that loses to a branch", failures)


def smoke_topk(failures: list[str]) -> None:
    print("[topk_ablation] k=3 -> k=4 gate")
    win = moe_topk_ablate.topk_ablation(lambda k: {"d0": 0.05 * (k - 4) ** 2},
                                        trained_k=3, candidate_ks=[4])
    check(win.recommended_k == 4, "k=4 recommended when it beats k=3", failures)
    lose = moe_topk_ablate.topk_ablation(lambda k: {"d0": 0.05 * (k - 3) ** 2},
                                         trained_k=3, candidate_ks=[4])
    check(lose.recommended_k == 3, "trained k kept when k=4 loses", failures)


def smoke_dflash2(failures: list[str]) -> None:
    print("[dflash2] speculator recipe emit")
    recipe = dflash._recipe_for_target("selfforge-35b")
    try:
        recipe.validate()
        check(True, "preset validates", failures)
    except Exception as err:  # noqa: BLE001
        check(False, f"preset validates ({err})", failures)
        return
    d = recipe.to_dict()
    check(d["draft_num_layers"] == 3 and d["draft_param_budget"] == 385_000_000,
          "3-layer ~385M draft", failures)
    check(d["resolved_tap_layer_ids"] == [4, 20, 36],
          f"tap layers resolved -> {d['resolved_tap_layer_ids']}", failures)
    yd = recipe.to_speculators_yaml_dict()
    check(yd.get("speculator_type") == "dflash2", "yaml dict emits speculator_type dflash2", failures)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--emit-json", type=Path)
    a = ap.parse_args(argv)

    try:
        cfg = load_config(a.config)
    except (OSError, ValueError) as err:
        ap.error(str(err))  # exit 2: nothing was checked, so this is not a failed check
    failures: list[str] = []
    validate_config(cfg, failures)
    smoke_moe_combine(failures)
    smoke_moe_soup(failures)
    smoke_topk(failures)
    smoke_dflash2(failures)

    receipt = {"schema": "selfforge-gen7-dryrun/1", "config": str(a.config),
               "ok": not failures, "failures": failures, "strong_rsi": scorecard()}
    print(json.dumps(receipt))
    if a.emit_json:
        a.emit_json.parent.mkdir(parents=True, exist_ok=True)
        a.emit_json.write_text(json.dumps(receipt, indent=2) + "\n")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
