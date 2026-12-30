#!/usr/bin/env python3
"""Keep trained catalyst adapters, so that one serves every later data set (WB #304).

A catalyst makes a post-trained model learn like a pretrained one again. It depends on that
model and on its own training recipe: the pretraining data, steps, rank and seed. It does not
depend on the new data, on lambda or on rho, so those are not in the key: the next data set
finds it again. Put everything that shaped the adapter into the recipe.

The key hashes the full contents of the checkpoint. Two models of one architecture have the
same tensor names, shapes and file sizes, and a key made of those would hand one model the
other's catalyst.

An entry is a PEFT adapter directory with a ``catalyst.json`` manifest. It appears in one
rename, so a reader never sees half of it. Every read checks the adapter's hash.

Usage::

    python3 scripts/catalyst_cache.py find  --cache DIR --post POST --recipe recipe.json
    python3 scripts/catalyst_cache.py store --cache DIR --post POST --recipe recipe.json --adapter ADAPTER

``find`` and ``store`` print the entry's path. Exit 0 when there is one, 1 when ``find`` has
none, 44 when an input or a damaged entry is refused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapter_soup_lab as soup  # noqa: E402
from catalyst_merge import REFUSE, Checkpoint, Refused, catalyst_targets  # noqa: E402

SCHEMA = "selfforge-catalyst-cache/1"
MANIFEST = "catalyst.json"
WEIGHTS = "adapter_model.safetensors"
_EXPERT = re.compile(r"(.*)\.experts\.(\d+)\.")


def file_digest(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def checkpoint_digest(path: Path) -> str:
    """The identity of a checkpoint: the names and contents of its weight files."""
    files = sorted(path.glob("*.safetensors"))
    if not files:
        raise Refused(f"{path}: no safetensors weights")
    return hashlib.sha256("".join(f"{f.name} {file_digest(f)}\n" for f in files).encode()).hexdigest()


def experts(names: Iterable[str]) -> set[tuple[str, int]]:
    """Every routed expert that has weights of its own, as (layer path, expert number)."""
    return {(m[1], int(m[2])) for m in map(_EXPERT.match, names) if m}


def cache_key(post: Path, recipe: Mapping[str, Any]) -> str:
    if not isinstance(recipe, Mapping) or not recipe:
        raise Refused("the recipe must be a JSON object that says how the adapter was trained")
    try:
        spec = json.dumps({"schema": SCHEMA, "post": checkpoint_digest(post), "recipe": recipe}, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise Refused(f"the recipe is not plain JSON: {error}") from error
    return hashlib.sha256(spec.encode()).hexdigest()


class CatalystCache:
    def __init__(self, root: Path):
        self.root = Path(root)

    def _load(self, key: str) -> Path | None:
        """The entry for ``key``, or None when it is not there. A damaged one raises."""
        entry = self.root / key
        if not entry.is_dir():
            return None
        try:
            manifest = json.loads((entry / MANIFEST).read_text())
            intact = manifest["key"] == key and manifest["sha256"] == {n: file_digest(entry / n) for n in (WEIGHTS, "adapter_config.json")}
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise Refused(f"{entry} is damaged: {error}") from error
        if not intact:
            raise Refused(f"{entry} is damaged: its files do not match its manifest")
        return entry

    def find(self, post: Path, recipe: Mapping[str, Any]) -> Path | None:
        return self._load(cache_key(post, recipe))

    def get_or_build(self, post: Path, recipe: Mapping[str, Any], build: Callable[[Path], None]) -> Path:
        """The cached adapter, or the one that ``build(directory)`` writes. A build that fails,
        or that does not fit the model, leaves no entry. A damaged entry is rebuilt."""
        key = cache_key(post, recipe)
        try:
            found = self._load(key)
        except Refused:
            found = None
        if found:
            return found
        self.root.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=".build-", dir=self.root))
        try:
            build(work)
            (work / MANIFEST).write_text(json.dumps(self._manifest(key, work, post, recipe), indent=2) + "\n")
            os.chmod(work, 0o755)
            try:
                os.rename(work, self.root / key)
            except OSError:  # another process stored the same key first, or a damaged entry is in the way
                try:
                    self._load(key)
                except Refused:
                    shutil.rmtree(self.root / key)  # only a damaged entry is ever removed
                    os.rename(work, self.root / key)
                except OSError:
                    pass  # the other process's entry is sound: use it
        finally:
            shutil.rmtree(work, ignore_errors=True)
        entry = self._load(key)
        if entry is None:
            raise Refused(f"{self.root / key} disappeared while it was stored")
        return entry

    @staticmethod
    def _manifest(key: str, work: Path, post: Path, recipe: Mapping[str, Any]) -> dict[str, Any]:
        weights, config = soup.load_adapter_dir(work)
        model = Checkpoint(post)
        targets = catalyst_targets(model, weights, config)
        for name, (key_a, key_b) in targets.items():
            shape = (weights[key_b].shape[0], weights[key_a].shape[1])
            if shape != model.shape(name):
                raise Refused(f"{name}: the adapter gives {shape}, the model has {model.shape(name)}")
        if not any(weights[key_b].any() for _, key_b in targets.values()):
            raise Refused("every lora_B is zero, so the adapter was never trained")
        routed = experts(model)
        return {"schema": SCHEMA, "key": key, "recipe": recipe, "layout": "moe" if routed else "dense",
                "experts": len(routed), "experts_with_adapter": len(experts(targets)), "modules": len(targets),
                "sha256": {name: file_digest(work / name) for name in (WEIGHTS, "adapter_config.json")}}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Catalyst adapter cache (WB #304)")
    ap.add_argument("command", choices=("find", "store"))
    for flag in ("--cache", "--post", "--recipe"):
        ap.add_argument(flag, type=Path, required=True)
    ap.add_argument("--adapter", type=Path, help="store: the trained adapter directory")
    args = ap.parse_args(argv)
    if (args.command == "store") != (args.adapter is not None):
        ap.error("--adapter goes with store, and store needs it")
    try:
        cache, recipe = CatalystCache(args.cache), json.loads(args.recipe.read_text())
        if args.command == "find":
            entry = cache.find(args.post, recipe)
        else:
            def copy(work: Path) -> None:
                for name in (WEIGHTS, "adapter_config.json"):
                    shutil.copy2(args.adapter / name, work / name)
            entry = cache.get_or_build(args.post, recipe, copy)
    except (Refused, OSError, ValueError) as error:
        print(json.dumps({"refused": str(error)}))
        return REFUSE
    if entry is None:
        print(json.dumps({"found": None}))
        return 1
    print(json.dumps({"found": str(entry), **json.loads((entry / MANIFEST).read_text())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
