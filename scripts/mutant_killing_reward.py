#!/usr/bin/env python3
"""Zero-FP mutant-killing unit-test reward scorer (HALO T1-06, verifiable RLVR).

RLVR reward for a *proposed unit test*: the test earns reward only by
killing real defects, and a test that would reject correct code earns
nothing — the zero-false-positive contract.

Scoring for ``mutant_killing_score(reference, mutants, test, inputs)``:

  1. ``test`` is run against ``reference`` first. Any failure or exception
     is a FALSE POSITIVE — the test is broken, not the code — reward 0.0.
  2. Every mutant is validated as *distinguishable*: it must produce a
     different result than ``reference`` on at least one input case. An
     equivalent mutant (identical outputs everywhere) is dropped from the
     denominator so no test is punished for failing to kill a non-defect.
  3. A mutant is KILLED when the test fails on it (returns falsy or
     raises). ``reward = killed / n_distinguishing_mutants``.

``make_python_mutants`` + ``load_fn`` give a deterministic stdlib path for
Python candidates: single-site flips over arithmetic, comparisons and
constants — one mutant per site (each operator of a chained comparison is
its own site), AST order, so the set is reproducible.

``test`` contract: ``test(candidate_fn) -> bool``; returning falsy or
raising means the candidate failed the test.

Stdlib only. ``python3 mutant_killing_reward.py --selftest``.
"""
from __future__ import annotations

import argparse
import ast
import copy
import sys
from typing import Any, Callable, Iterable, Iterator, Sequence

SCHEMA = "mutant-killing-reward/1"
MAX_MUTANTS = 64

_BINOP_SWAP = {ast.Add: ast.Sub, ast.Sub: ast.Add,
               ast.Mult: ast.Add, ast.Div: ast.Mult, ast.Mod: ast.Mult}
_CMPOP_SWAP = {ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
               ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE,
               ast.GtE: ast.Gt, ast.Is: ast.IsNot, ast.In: ast.NotIn}


# ------------------------------------------------------------- mutagenesis

def _flips(node: ast.AST) -> Iterator[tuple[str, Any]]:
    """Every single flip ``node`` allows, as (field, mutated value)."""
    if isinstance(node, (ast.BinOp, ast.AugAssign)):
        if type(node.op) in _BINOP_SWAP:
            yield "op", _BINOP_SWAP[type(node.op)]()
    elif isinstance(node, ast.Compare):
        for i, op in enumerate(node.ops):    # ``a < b < c`` is two sites
            if type(op) in _CMPOP_SWAP:
                yield "ops", [*node.ops[:i], _CMPOP_SWAP[type(op)](),
                              *node.ops[i + 1:]]
    elif isinstance(node, ast.Constant) and type(node.value) is int:
        yield "value", node.value + 1


def make_python_mutants(source: str, *, max_mutants: int = MAX_MUTANTS
                        ) -> list[tuple[str, ast.AST]]:
    """Deterministic single-site mutants of ``source``: (tag, mutated tree)."""
    tree = ast.parse(source)
    mutants: list[tuple[str, ast.AST]] = []
    seen: set[str] = set()
    sites = [(node, *flip) for node in ast.walk(tree) for flip in _flips(node)]
    for site, (node, name, value) in enumerate(sites):
        if len(mutants) >= max_mutants:
            break
        original = getattr(node, name)
        setattr(node, name, value)
        mut = copy.deepcopy(tree)
        setattr(node, name, original)
        key = ast.dump(mut)
        if key not in seen:
            seen.add(key)
            mutants.append((f"site{site}", mut))
    return mutants


def load_fn(tree_or_source: ast.AST | str, fn_name: str) -> Callable:
    """Compile source/AST and return the named callable from a fresh ns."""
    if isinstance(tree_or_source, ast.AST):
        tree_or_source = ast.unparse(tree_or_source)
    ns: dict[str, Any] = {}
    exec(compile(tree_or_source, "<mutant>", "exec"), ns)
    fn = ns.get(fn_name)
    if not callable(fn):
        raise ValueError(f"{fn_name!r} not defined as a callable")
    return fn


# ---------------------------------------------------------------- scoring

def _run(fn: Callable, args: tuple) -> Any:
    args = copy.deepcopy(args)  # a candidate may mutate its inputs in place
    try:
        return fn(*args)
    except Exception as exc:  # noqa: BLE001 — any failure is data, not fatal
        return ("__exception__", type(exc).__name__)


def _passes(test: Callable, candidate: Callable) -> bool:
    try:
        return bool(test(candidate))
    except Exception:
        return False


def mutant_killing_score(
    reference: Callable,
    mutants: Iterable[tuple[str, Callable]],
    test: Callable,
    inputs: Sequence[tuple] = (),
) -> dict[str, Any]:
    """Zero-FP reward for a proposed unit test.

    ``reference`` — known-correct callable. ``mutants`` — ``(tag, fn)``
    defect candidates. ``test`` — the proposed test ``fn -> bool``.
    ``inputs`` — arg tuples used to prove each mutant is distinguishable
    (mutant output differs from reference on >= 1 case); with no inputs
    nothing is proven, so the verdict is ``no_distinguishing_mutants``.
    """
    mutants = list(mutants)
    if not mutants:
        raise ValueError("need at least one mutant to score against")
    if not _passes(test, reference):
        return {"schema": SCHEMA, "verdict": "false_positive", "reward": 0.0,
                "killed": [], "survived": [], "equivalent": []}
    valid, equivalent = [], []
    for tag, m in mutants:
        if all(_run(m, a) == _run(reference, a) for a in inputs):
            equivalent.append(tag)
        else:
            valid.append((tag, m))
    if not valid:
        return {"schema": SCHEMA, "verdict": "no_distinguishing_mutants",
                "reward": 0.0, "killed": [], "survived": [],
                "equivalent": equivalent}
    killed = [tag for tag, m in valid if not _passes(test, m)]
    survived = [tag for tag, _ in valid if tag not in set(killed)]
    return {"schema": SCHEMA, "verdict": "scored",
            "reward": len(killed) / len(valid),
            "killed": killed, "survived": survived,
            "equivalent": equivalent}


# --------------------------------------------------------------------- CLI

def _selftest() -> int:
    src = ("def add_mul(a, b):\n"
           "    t = a + b\n"
           "    if t >= 0:\n"
           "        return t * 2\n"
           "    return -t\n")
    ref = load_fn(src, "add_mul")
    muts = [(tag, load_fn(tree, "add_mul"))
            for tag, tree in make_python_mutants(src)]
    inputs = [(2, 3), (-5, 1)]
    good = mutant_killing_score(ref, muts,
                                lambda f: all(f(*a) == ref(*a) for a in inputs),
                                inputs)
    assert good["verdict"] == "scored" and good["reward"] == 1.0, good
    bad = mutant_killing_score(ref, muts, lambda f: True, inputs)
    assert bad["reward"] == 0.0, bad
    fp = mutant_killing_score(ref, muts, lambda f: False, inputs)
    assert fp["verdict"] == "false_positive" and fp["reward"] == 0.0, fp
    print("mutant_killing_reward selftest: pass")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    ap.error("--selftest required (scorer API is import-only)")


if __name__ == "__main__":
    sys.exit(main())
