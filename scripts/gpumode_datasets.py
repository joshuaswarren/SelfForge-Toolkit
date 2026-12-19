#!/usr/bin/env python3
"""Schema-validated loaders for the GPU Mode public datasets.

Datasets (both under the June 9 Researcher Reciprocity License v1.0 — see
data/researcher-reciprocity-license-1.0.txt):

  kernelbook  GPUMODE/KernelBook    18,162 PyTorch -> Triton pairs generated
                                   by TorchInductor (PyTorch 2.5.0).
  kernelbot   GPUMODE/kernelbot-data 641,728 KernelBot competition
                                   submissions: AMD MI300, NVIDIA Blackwell
                                   NVFP4, Helion B200, Trimul, PMPP v2,
                                   linalg, leaderboards. Failed and passing
                                   rows are both loaded — pass/fail is data,
                                   not a filter.

Schemas are declared in data/gpumode_datasets.json (type names: string, int,
float, bool, list[string], timestamp, binary, struct, any). `required` fields
must be present and type-correct; other declared fields are checked when
present; undeclared extra fields are counted as warnings, not errors, so an
upstream column add does not break the loader.

CLI:
  gpumode_datasets.py configs
  gpumode_datasets.py validate <dataset> <config> --input FILE
  gpumode_datasets.py pairs <dataset> <config> --input FILE --out FILE
      [--only-passing] [--max N]
  gpumode_datasets.py stats <dataset> <config> --input FILE
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO / "data" / "gpumode_datasets.json"


class SchemaError(Exception):
    """A record or file failed validation against the declared schema."""


def load_config(path: Path = CONFIG_PATH) -> dict:
    return json.loads(path.read_text())


def dataset_cfg(cfg: dict, dataset: str) -> dict:
    try:
        return cfg["datasets"][dataset]
    except KeyError:
        raise SchemaError(
            f"unknown dataset {dataset!r}; known: {sorted(cfg['datasets'])}")


def config_cfg(cfg: dict, dataset: str, config: str) -> dict:
    ds = dataset_cfg(cfg, dataset)
    try:
        return ds["configs"][config]
    except KeyError:
        raise SchemaError(
            f"unknown {dataset} config {config!r}; known: {sorted(ds['configs'])}")


_TYPE_CHECKS = {
    "string": lambda v: isinstance(v, str),
    "int": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "float": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "bool": lambda v: isinstance(v, bool),
    "list[string]": lambda v: isinstance(v, (list, tuple)) and all(
        isinstance(x, str) for x in v),
    "timestamp": lambda v: isinstance(v, (str, _dt.datetime, _dt.date)),
    "binary": lambda v: isinstance(v, (bytes, bytearray, str)),
    "struct": lambda v: isinstance(v, dict),
    "any": lambda v: True,
}


def validate_record(record: dict, conf: dict) -> tuple[list[str], list[str]]:
    """(errors, undeclared_fields) for one record."""
    if not isinstance(record, dict):
        return ["record is not an object"], []
    fields = conf["fields"]
    required = set(conf.get("required", []))
    errors = []
    for name in required:
        if name not in record:
            errors.append(f"missing required field {name!r}")
    for name, value in record.items():
        if name == "__index_level_0__":
            continue
        spec = fields.get(name)
        if spec is None:
            continue
        if value is None:
            if name in required:
                errors.append(f"required field {name!r} is null")
            continue
        if not _TYPE_CHECKS[spec](value):
            errors.append(
                f"field {name!r}: expected {spec}, got {type(value).__name__}")
    return errors, sorted(set(record) - set(fields) - {"__index_level_0__"})


def _iter_json(path: Path):
    data = json.loads(path.read_text())
    if not isinstance(data, list):
        raise SchemaError(f"{path}: top level must be a JSON array")
    yield from data


def _iter_jsonl(path: Path):
    for line in path.read_text().splitlines():
        if line.strip():
            yield json.loads(line)


def _iter_parquet(path: Path):
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise SchemaError(
            "pyarrow is required to read parquet input; "
            "pip install pyarrow or convert the file to .jsonl first")
    table = pq.read_table(path)
    yield from table.to_pylist()


def iter_raw(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        yield from _iter_parquet(path)
    elif suffix == ".jsonl":
        yield from _iter_jsonl(path)
    elif suffix == ".json":
        yield from _iter_json(path)
    else:
        raise SchemaError(f"{path}: unsupported format {suffix!r} "
                          "(want .parquet, .json or .jsonl)")


def iter_records(dataset: str, config: str, path: Path, stats: dict,
                 strict: bool = True, max_errors: int = 25,
                 cfg: dict | None = None):
    """Validated records; mutates `stats` {rows, errors, error_samples,
    extra_fields}. strict=True raises SchemaError on too many bad rows and
    skips bad rows as it goes."""
    cfg = cfg or load_config()
    conf = config_cfg(cfg, dataset, config)
    stats.setdefault("rows", 0)
    stats.setdefault("errors", 0)
    stats.setdefault("error_samples", [])
    stats.setdefault("extra_fields", set())
    for i, rec in enumerate(iter_raw(path)):
        stats["rows"] += 1
        errs, extras = validate_record(rec, conf)
        stats["extra_fields"].update(extras)
        if errs:
            stats["errors"] += 1
            if len(stats["error_samples"]) < 5:
                stats["error_samples"].append(
                    f"row {i}: " + "; ".join(errs))
            if strict and stats["errors"] >= max_errors:
                raise SchemaError(
                    f"{path}: {stats['errors']} invalid rows: "
                    + "\n".join(stats["error_samples"]))
            continue
        yield rec
    if strict and stats["errors"]:
        raise SchemaError(
            f"{path}: {stats['errors']}/{stats['rows']} rows failed "
            f"validation: " + "\n".join(stats["error_samples"]))


def _text(value) -> str:
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, _dt.datetime):
        return value.isoformat()
    return str(value)


def to_pair(dataset: str, config: str, rec: dict,
            ds_meta: dict, conf: dict) -> dict:
    """Record -> flat pair {id, topic, tags, sources, prompt, response},
    the shape prepare_corpus.py consumes directly."""
    p = conf["pair"]
    rid = _text(rec[p["id_field"]])
    code = _text(rec[p["response_field"]])
    if dataset == "kernelbook":
        prompt = (
            "Translate this PyTorch program to equivalent Triton code.\n\n"
            + _text(rec[p["prompt_field"]]))
        tags = ["kernelbook", "pytorch-to-triton", "torchinductor",
                "synthetic" if rec.get("synthetic") else "real-repo"]
        sources = [ds_meta["url"], rec.get("repo_link") or ds_meta["url"]]
        topic = "pytorch->triton/" + (rec.get("module_name") or "module")
    else:
        problem = _text(rec.get("problem_name") or rec.get("file_name")
                        or "kernel")
        passed_field = p.get("passed_field", "passed")
        passed = rec.get(passed_field)
        runner = rec.get("runner") or "unknown-runner"
        mode = rec.get("mode") or rec.get("run_mode") or "unknown-mode"
        score = rec.get("score", rec.get("run_score"))
        prompt = (f"KernelBot competition submission for problem "
                  f"'{problem}', benchmarked on {runner} ({mode} mode).")
        if score is not None:
            prompt += f" Reported score: {score}."
        tags = ["kernelbot", config, problem, runner,
                "passed" if passed else "failed", str(mode)]
        sources = [ds_meta["url"]]
        topic = f"kernelbot/{problem}"
    return {"id": f"{dataset}-{config}-{rid}", "topic": topic, "tags": tags,
            "sources": sources, "prompt": prompt, "response": code}


def _scan(cfg: dict, args, out=None):
    ds = dataset_cfg(cfg, args.dataset)
    conf = config_cfg(cfg, args.dataset, args.config)
    stats = {"rows": 0, "errors": 0, "error_samples": [], "extra_fields": set(),
             "kept": 0, "passed": 0, "failed": 0}
    passed_field = conf.get("pair", {}).get("passed_field", "passed")
    for rec in iter_records(args.dataset, args.config, Path(args.input),
                            stats, strict=args.strict, cfg=cfg):
        passed = rec.get(passed_field)
        if passed is True:
            stats["passed"] += 1
        elif passed is False:
            stats["failed"] += 1
        if out is not None:
            if args.only_passing and passed is not True:
                continue
            if args.max and stats["kept"] >= args.max:
                break
            out.write(json.dumps(to_pair(args.dataset, args.config, rec,
                                         ds, conf)) + "\n")
        stats["kept"] += 1
    return stats


def _cmd_configs(cfg: dict, _args):
    for name, ds in cfg["datasets"].items():
        print(f"{name}: {ds['hf_id']} ({ds['expected_rows']:,} rows)")
        for cname, c in ds["configs"].items():
            req = len(c.get("required", []))
            print(f"  {cname}: {c['file']} "
                  f"({c.get('expected_rows', '?'):,} rows, "
                  f"{len(c['fields'])} fields, {req} required)")
    return 0


def _cmd_validate(cfg: dict, args):
    conf = config_cfg(cfg, args.dataset, args.config)
    stats = _scan(cfg, args)
    print(f"valid rows: {stats['kept']:,} / {stats['rows']:,} "
          f"(errors: {stats['errors']}, "
          f"expected_rows: {conf.get('expected_rows')})")
    if stats["extra_fields"]:
        print("undeclared columns seen:",
              ", ".join(sorted(stats["extra_fields"])))
    return 0 if not (stats["errors"] and args.strict) else 1


def _refuse_alias(src: str, dst: str) -> None:
    """Refuse an output that is the input file under any name (same path,
    symlink or hardlink), before either file is opened."""
    s, d = Path(src), Path(dst)
    same = s.resolve() == d.resolve()
    if not same and d.exists() and s.exists():
        same = os.path.samestat(s.stat(), d.stat())
    if same:
        raise SchemaError(f"--out {dst} is the same file as --input {src}")


def _scan_to_file(cfg: dict, args, dst: str) -> dict:
    """Scan into a temp file beside `dst`; os.replace only on success, so a
    schema failure or crash never truncates an existing output."""
    d = Path(dst)
    fd, tmp = tempfile.mkstemp(dir=d.parent, prefix=f".{d.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as out:
            stats = _scan(cfg, args, out=out)
        if d.exists():
            os.chmod(tmp, d.stat().st_mode & 0o7777)
        else:
            umask = os.umask(0)
            os.umask(umask)
            os.chmod(tmp, 0o666 & ~umask)
        os.replace(tmp, d)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return stats


def _cmd_pairs(cfg: dict, args):
    conf = config_cfg(cfg, args.dataset, args.config)
    if not conf.get("pair"):
        raise SchemaError(
            f"{args.dataset}/{args.config} has no pair projection; "
            "it is a stats/validate-only config")
    _refuse_alias(args.input, args.out)
    stats = _scan_to_file(cfg, args, args.out)
    print(f"wrote {stats['kept']:,} pairs to {args.out} "
          f"(passed: {stats['passed']:,}, failed/unknown: {stats['failed']:,}, "
          f"errors skipped: {stats['errors']})")
    return 0


def _cmd_stats(cfg: dict, args):
    stats = _scan(cfg, args)
    conf = config_cfg(cfg, args.dataset, args.config)
    exp = conf.get("expected_rows")
    print(f"rows: {stats['rows']:,} (expected {exp}; "
          f"{'match' if exp == stats['rows'] else 'MISMATCH'})")
    print(f"passed: {stats['passed']:,}  failed/unknown: {stats['failed']:,}  "
          f"invalid: {stats['errors']}")
    if stats["extra_fields"]:
        print("undeclared columns:", ", ".join(sorted(stats["extra_fields"])))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config-json", default=str(CONFIG_PATH))
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("configs")

    for name in ("validate", "stats"):
        p = sub.add_parser(name)
        p.add_argument("dataset", choices=["kernelbook", "kernelbot"])
        p.add_argument("config")
        p.add_argument("--input", required=True)
        p.add_argument("--no-strict", dest="strict",
                       action="store_false", default=True)

    p = sub.add_parser("pairs")
    p.add_argument("dataset", choices=["kernelbook", "kernelbot"])
    p.add_argument("config")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--only-passing", action="store_true",
                   help="drop failed/unknown rows (default keeps them — "
                        "pass/fail is data)")
    p.add_argument("--max", type=int, default=0)
    p.add_argument("--no-strict", dest="strict",
                   action="store_false", default=True)

    args = ap.parse_args(argv)
    cfg = load_config(Path(args.config_json))
    try:
        if args.cmd == "configs":
            return _cmd_configs(cfg, args)
        if args.cmd == "validate":
            return _cmd_validate(cfg, args)
        if args.cmd == "pairs":
            return _cmd_pairs(cfg, args)
        return _cmd_stats(cfg, args)
    except SchemaError as e:
        print(f"schema error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
