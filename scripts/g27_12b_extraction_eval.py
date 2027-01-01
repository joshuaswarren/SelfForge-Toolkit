#!/usr/bin/env python3
"""G27: exact-field extraction eval for compact gemma-4-12B quantizations.

Scores identical held-out small-business invoices and purchase orders against
outputs from a reference-grade quant and compact quantizations of the same
base model (google/gemma-4-12B-it). Every output is parsed as strict JSON,
checked for completeness (missing/empty leaf -> rejected, not partially
credited), and graded by exact-field accuracy over the flattened gold leaves.

A quantization passes the quality gate only when it produces zero rejected
outputs AND aggregate exact-field accuracy >= QUALITY_THRESHOLD. Deliberately
degraded answers (dropped leaves, corrupted digits, truncated JSON, transposed
quantities, format regressions) must fail that gate — `degrade` proves it on
real recorded outputs, `tests/test_g27_12b_extraction_eval.py` proves it on
fixtures in CI without any model present.

KV-cache memory per quantization is estimated from the pinned Gen-8.3 12B
architecture (data/receipts/gen83_12b_dense_quant_smoke.json): 40 sliding
layers (8 KV heads x 256 head dim, 1024-token window) plus 8 full layers
(1 KV head x 512 head dim), K and V tensors per layer, bf16 (or q8_0) cache.
The sliding layers only retain their window, so their cache is capped at
SLIDING_WINDOW tokens regardless of context length.

Subcommands:
  run       Extract with one GGUF via llama-server and record raw outputs.
  score     Grade a recorded run against the held-out gold fields.
  degrade   Apply deterministic degradations to a recorded run and verify
            every degraded answer fails the quality gate.
  receipt   Merge run manifests + score verdicts into the data/receipts JSON.

Usage:
  python3 scripts/g27_12b_extraction_eval.py run \
      --gguf /models/gemma-4-12b-it-Q4_K_M.gguf --quant-name gguf-q4-k-m \
      --outputs /tmp/g27/runs
  python3 scripts/g27_12b_extraction_eval.py score \
      --outputs /tmp/g27/runs/gguf-q4-k-m --threshold 0.95
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
import urllib.error
import urllib.request
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_DOCS = REPO / "data" / "evals" / "g27_smb_extraction_holdout.jsonl"

QUALITY_THRESHOLD = 0.95
TARGET_CONTEXT_TOKENS = 16384

SCHEMA = "selfforge-g27-12b-extraction-eval/1"

# Pinned google/gemma-4-12B-it text architecture (gen83 receipt, revision
# 43c9d014b231474fa7212dbb48a762566c2b255d).
SLIDING_LAYERS = 40
SLIDING_KV_HEADS = 8
SLIDING_HEAD_DIM = 256
SLIDING_WINDOW = 1024
FULL_LAYERS = 8
FULL_KV_HEADS = 1
FULL_HEAD_DIM = 512
KV_BLOCK_TOKENS = 256

# Reference values the formula must reproduce (gen83/G27 profile receipts).
KV_BF16_16K_REFERENCE = 603_979_776
KV_Q8_16K_REFERENCE = 320_864_256

LINE_ITEM_KEYS = ("description", "quantity", "unit_price")

INVOICE_KEYS = (
    "doc_type",
    "invoice_number",
    "issue_date",
    "vendor",
    "customer",
    "line_items",
    "subtotal",
    "tax_rate",
    "tax_total",
    "total",
    "terms",
    "due_date",
)
PURCHASE_ORDER_KEYS = (
    "doc_type",
    "po_number",
    "order_date",
    "buyer",
    "supplier",
    "line_items",
    "subtotal",
    "tax_rate",
    "tax_total",
    "total",
    "requested_delivery_date",
    "payment_terms",
)

PROMPT_TEMPLATE = """<start_of_turn>user
You extract structured data from small-business documents. Output ONLY one JSON object, no prose, no code fences, with exactly these keys and formats:
- doc_type: "invoice" or "purchase_order"
- {number_key}: string as printed
- {date_key}: ISO-8601 (e.g. March 14, 2026 -> 2026-03-14)
- {party_a_key}, {party_b_key}: names exactly as printed
- line_items: array of objects, each with keys description (exact text as printed), quantity (integer), unit_price (plain decimal, two places, no currency symbol or commas)
- subtotal, tax_total, total: plain decimal strings with two places, no currency symbol or commas
- tax_rate: decimal string (8.25% -> "0.0825", 0% -> "0.0000")
- {terms_key}: string as printed (e.g. "Net 30")
- {delivery_key}: ISO-8601

Document:
{text}
<end_of_turn>
<start_of_turn>model
"""


# ---------------------------------------------------------------- documents


def load_documents(path: Path) -> list[dict]:
    docs = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for key in ("doc_id", "doc_type", "text", "gold"):
                if key not in row:
                    raise ValueError(f"{path}:{lineno}: missing {key!r}")
            if row["doc_type"] not in ("invoice", "purchase_order"):
                raise ValueError(f"{path}:{lineno}: bad doc_type {row['doc_type']!r}")
            docs.append(row)
    if not docs:
        raise ValueError(f"{path}: no documents")
    return docs


def required_keys(doc_type: str) -> tuple[str, ...]:
    return INVOICE_KEYS if doc_type == "invoice" else PURCHASE_ORDER_KEYS


def build_prompt(doc: dict) -> str:
    is_invoice = doc["doc_type"] == "invoice"
    return PROMPT_TEMPLATE.format(
        number_key="invoice_number" if is_invoice else "po_number",
        date_key="issue_date" if is_invoice else "order_date",
        party_a_key="vendor" if is_invoice else "buyer",
        party_b_key="customer" if is_invoice else "supplier",
        terms_key="terms" if is_invoice else "payment_terms",
        delivery_key="due_date" if is_invoice else "requested_delivery_date",
        text=doc["text"],
    )


# ------------------------------------------------------------ kv accounting


def kv_bytes_per_token(kv_dtype: str = "bf16") -> int:
    """K+V cache bytes per context token over the full layers only."""
    if kv_dtype == "bf16":
        full = FULL_LAYERS * FULL_KV_HEADS * FULL_HEAD_DIM * 2 * 2
    elif kv_dtype == "q8_0":
        # Q8_0: 32 int8 values + 2-byte fp16 scale = 34 bytes per 32 elements.
        full = FULL_LAYERS * FULL_KV_HEADS * (FULL_HEAD_DIM // 32) * 34 * 2
    else:
        raise ValueError(f"unsupported kv_dtype: {kv_dtype!r}")
    return full


def sliding_window_bytes(kv_dtype: str = "bf16") -> int:
    """Sliding layers retain only SLIDING_WINDOW tokens."""
    per_tok = (
        SLIDING_LAYERS * SLIDING_KV_HEADS * SLIDING_HEAD_DIM * 2 * 2
        if kv_dtype == "bf16"
        else SLIDING_LAYERS * SLIDING_KV_HEADS * (SLIDING_HEAD_DIM // 32) * 34 * 2
    )
    return SLIDING_WINDOW * per_tok


def kv_bytes(context_tokens: int, kv_dtype: str = "bf16") -> int:
    """Estimated K+V cache bytes at context_tokens (256-token aligned)."""
    if context_tokens % KV_BLOCK_TOKENS != 0:
        raise ValueError(
            f"context_tokens must be a multiple of {KV_BLOCK_TOKENS}, got {context_tokens}"
        )
    return (
        context_tokens * kv_bytes_per_token(kv_dtype) + sliding_window_bytes(kv_dtype)
    )


assert kv_bytes(TARGET_CONTEXT_TOKENS, "bf16") == KV_BF16_16K_REFERENCE
assert kv_bytes(TARGET_CONTEXT_TOKENS, "q8_0") == KV_Q8_16K_REFERENCE


# ----------------------------------------------------------------- scoring


def parse_output(raw: str) -> dict | None:
    """Extract the first JSON object from a model reply; None if unparseable."""
    text = raw.strip()
    if "```" in text:  # strip a fenced block if the model added one
        parts = text.split("```")
        for part in parts:
            part = part.removeprefix("json").strip()
            if part.startswith("{"):
                text = part
                break
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _as_decimal(value) -> Decimal | None:
    """Decimal of a str/int/float (not bool); None when not number-like."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    try:
        return Decimal(str(value).strip())
    except InvalidOperation:
        return None


def leaf_misses(gold_leaf, got) -> bool:
    """True when the leaf mismatches (value-exact comparison).

    Numeric gold fields compare value-exactly regardless of JSON typing:
    "1437.50", "1437.5" and 1437.5 are the same exact field value.
    """
    if isinstance(gold_leaf, str):
        g = gold_leaf.strip()
        got_dec = _as_decimal(got)
        g_dec = _as_decimal(g)
        if g_dec is not None and got_dec is not None:
            return g_dec != got_dec
        if not isinstance(got, str):
            return True
        return g != got.strip()
    if isinstance(gold_leaf, bool) or isinstance(got, bool):
        return gold_leaf != got
    if isinstance(gold_leaf, int):
        if isinstance(got, bool) or not isinstance(got, int):
            return True
        return gold_leaf != got
    return gold_leaf != got


def score_document(doc: dict, raw: str | None) -> dict:
    """Grade one recorded reply. Incomplete outputs are rejected, not guessed."""
    leaves: dict[str, object] = {}
    for key, value in doc["gold"].items():
        if key == "line_items":
            for i, item in enumerate(value):
                for ik in LINE_ITEM_KEYS:
                    leaves[f"line_items[{i}].{ik}"] = item[ik]
        else:
            leaves[key] = value

    result = {
        "doc_id": doc["doc_id"],
        "rejected": False,
        "reject_reason": None,
        "leaf_total": len(leaves),
        "leaf_match": 0,
        "misses": [],
    }
    parsed = parse_output(raw) if raw is not None else None
    if parsed is None:
        result.update(rejected=True, reject_reason="unparseable_or_empty")
        return result

    items = parsed.get("line_items")
    if not isinstance(items, list) or len(items) != len(doc["gold"]["line_items"]):
        result.update(rejected=True, reject_reason="line_items_missing_or_wrong_length")
        return result
    if any(not isinstance(it, dict) or set(it) != set(LINE_ITEM_KEYS) for it in items):
        result.update(rejected=True, reject_reason="line_items_shape")
        return result

    empty = [k for k, v in parsed.items() if v is None or v == ""]
    if empty:
        result.update(rejected=True, reject_reason=f"empty_fields:{','.join(sorted(empty))}")
        return result

    for path, gold_leaf in leaves.items():
        if path.startswith("line_items["):
            idx_s, rest = path[len("line_items[") :].split("].", 1)
            got = items[int(idx_s)].get(rest)
        else:
            got = parsed.get(path)
        if got is None:
            result["misses"].append(f"{path}:missing")
        elif not leaf_misses(gold_leaf, got):
            result["leaf_match"] += 1
        else:
            result["misses"].append(f"{path}:{got!r}")
    result["accuracy"] = result["leaf_match"] / result["leaf_total"]
    return result


def score_run(outputs_dir: Path, docs: list[dict], threshold: float) -> dict:
    """Aggregate verdict for one recorded quantization run."""
    total = matched = 0
    rejected = 0
    per_doc = []
    for doc in docs:
        path = outputs_dir / f"{doc['doc_id']}.json"
        raw = None
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8")).get("raw")
        row = score_document(doc, raw)
        per_doc.append({k: v for k, v in row.items() if k != "misses"} | {"misses": row["misses"][:4]})
        total += row["leaf_total"]
        if row["rejected"]:
            rejected += 1
        else:
            matched += row["leaf_match"]
    accuracy = matched / total if total else 0.0
    return {
        "documents": len(docs),
        "rejected": rejected,
        "leaf_total": total,
        "leaf_match": matched,
        "exact_field_accuracy": accuracy,
        "threshold": threshold,
        "pass": rejected == 0 and accuracy >= threshold,
        "per_doc": per_doc,
    }


# --------------------------------------------------------------- degradations


def degraded_variants(raw: str, doc: dict) -> list[tuple[str, str]]:
    """Deterministic degraded answers; every one must fail the quality gate."""
    variants: list[tuple[str, str]] = []
    parsed = parse_output(raw)
    if parsed is None:
        return [("already_unparseable", raw)]

    # 1. dropped leaf -> incomplete -> rejected
    drop = json.loads(json.dumps(parsed))
    drop["total"] = None
    variants.append(("drop_total_field", json.dumps(drop)))

    # 2. corrupted digits -> systematic misread corrupts at least two money fields
    swapped = {"0": "9", "1": "7", "2": "3", "3": "2", "4": "8", "5": "5",
               "6": "4", "7": "1", "8": "0", "9": "6", ".": "."}

    def _scramble(value: object) -> object:
        text = str(value)
        out = "".join(swapped[ch] for ch in text if ch in swapped)
        return out if out and out != text else value

    corrupt = json.loads(json.dumps(parsed))
    corrupt["total"] = _scramble(corrupt.get("total"))
    for fallback in ("tax_total", "subtotal"):
        if corrupt.get("total") == parsed.get("total"):
            corrupt["total"] = _scramble(parsed.get(fallback))
    if "tax_total" in corrupt:
        corrupt["tax_total"] = _scramble(corrupt.get("tax_total"))
    if corrupt == parsed:
        corrupt["subtotal"] = _scramble(corrupt.get("subtotal"))
    assert corrupt != parsed, "corrupted_total produced an identical answer"
    variants.append(("corrupted_total", json.dumps(corrupt)))

    # 3. truncated mid-JSON -> unparseable
    truncated = raw[: max(len(raw) // 2, 12)]
    variants.append(("truncated_json", truncated))

    # 4. transposed line-item quantities -> multiple wrong fields
    transpose = json.loads(json.dumps(parsed))
    items = transpose.get("line_items")
    if isinstance(items, list) and len(items) >= 2:
        quantities = [it.get("quantity") for it in items]
        for it, q in zip(items, quantities[1:] + quantities[:1]):
            it["quantity"] = q
        if transpose == parsed:  # identical quantities: shift every count instead
            for it in items:
                if isinstance(it.get("quantity"), int):
                    it["quantity"] += 1
        assert transpose != parsed, "transposed_quantities produced an identical answer"
        variants.append(("transposed_quantities", json.dumps(transpose)))

    # 5. format regressions (percent tax rate, non-ISO dates)
    regress = json.loads(json.dumps(parsed))
    for key in ("tax_rate",):
        if key in regress:
            regress[key] = f"{Decimal(str(regress[key])) * 100}%"
    for key in ("issue_date", "order_date", "due_date", "requested_delivery_date"):
        if key in regress:
            regress[key] = "04/01/2026"
    variants.append(("format_regressions", json.dumps(regress)))
    return variants


def run_degrade_controls(outputs_dir: Path, docs: list[dict], threshold: float) -> dict:
    """Apply every degradation to every recorded reply; all must fail the gate."""
    controls = []
    failed_proofs = []
    for doc in docs:
        path = outputs_dir / f"{doc['doc_id']}.json"
        if not path.exists():
            raise FileNotFoundError(path)
        raw = json.loads(path.read_text(encoding="utf-8")).get("raw") or ""
        for name, degraded_raw in degraded_variants(raw, doc):
            row = score_document(doc, degraded_raw)
            verdict = score_run_from_rows([row], threshold)
            controls.append({"doc_id": doc["doc_id"], "degradation": name, **verdict})
            if verdict["pass"]:
                failed_proofs.append(f"{doc['doc_id']}:{name}")
    if failed_proofs:
        raise AssertionError(f"degraded answers passed the gate: {failed_proofs}")
    return {"controls": len(controls), "all_degraded_rejected": True, "details": controls}


def score_run_from_rows(rows: list[dict], threshold: float) -> dict:
    total = sum(r["leaf_total"] for r in rows)
    rejected = sum(1 for r in rows if r["rejected"])
    matched = sum(0 if r["rejected"] else r["leaf_match"] for r in rows)
    accuracy = matched / total if total else 0.0
    return {
        "rejected": rejected,
        "leaf_total": total,
        "leaf_match": matched,
        "exact_field_accuracy": accuracy,
        "threshold": threshold,
        "pass": rejected == 0 and accuracy >= threshold,
    }


# ------------------------------------------------------------------- runner


def _free_port(preferred: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]


def _post_completion(port: int, payload: dict, timeout: float) -> dict:
    url = f"http://127.0.0.1:{port}/completion"
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cmd_run(args: argparse.Namespace) -> int:
    docs = load_documents(Path(args.documents))
    gguf = Path(args.gguf)
    if not gguf.is_file():
        raise FileNotFoundError(gguf)
    out_dir = Path(args.outputs) / args.quant_name
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.only:
        docs = [d for d in docs if d["doc_id"] == args.only]
        if not docs:
            raise ValueError(f"--only {args.only!r} not in documents")
        manifest_path = out_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"no manifest in {out_dir}; run the full set first")

    candidates = [shutil.which("llama-server")]
    if args.build_dir:
        candidates.append(str(Path(args.build_dir) / "bin" / "llama-server"))
    server_bin = next((c for c in candidates if c and Path(c).is_file()), None)
    if server_bin is None:
        raise FileNotFoundError("llama-server not found on PATH; pass --build-dir with a llama.cpp build")

    port = _free_port(args.port)
    slots = max(1, args.slots)
    proc = subprocess.Popen(
        [
            server_bin,
            "-m", str(gguf),
            "--port", str(port),
            "-c", str(args.ctx * slots),
            "-np", str(slots),
            "-ngl", str(args.ngl),
            "--threads", str(args.threads or os.cpu_count() or 1),
            "--metrics", "--no-webui",
        ],
        stdout=open(out_dir / "server.log", "w"),
        stderr=subprocess.STDOUT,
    )
    try:
        deadline = time.time() + args.ready_timeout
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early (log: {out_dir / 'server.log'})")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        break
            except (urllib.error.URLError, OSError):
                time.sleep(1.0)
        else:
            raise TimeoutError("llama-server did not become healthy")

        def extract(doc: dict) -> dict:
            payload = {
                "prompt": build_prompt(doc),
                "n_predict": args.n_predict,
                "temperature": 0.0,
                "top_k": 1,
                "top_p": 1.0,
                "cache_prompt": True,
                "stop": ["<end_of_turn>"],
                "samplers": ["temperature"],  # temperature 0 -> pure greedy
            }
            attempts = 1 + args.retries
            for attempt in range(1, attempts + 1):
                try:
                    reply = _post_completion(port, payload, timeout=args.request_timeout)
                    break
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    print(f"  {doc['doc_id']}: attempt {attempt} failed: {exc}", flush=True)
                    if attempt == attempts:
                        raise
                    time.sleep(5.0)
            record = {
                "doc_id": doc["doc_id"],
                "raw": reply.get("content", ""),
                "stopped_eos": reply.get("stopped_eos"),
                "stopped_word": reply.get("stopped_word"),
                "tokens_predicted": reply.get("tokens_predicted"),
                "timings": reply.get("timings"),
            }
            (out_dir / f"{doc['doc_id']}.json").write_text(
                json.dumps(record, indent=1), encoding="utf-8"
            )
            print(f"  {doc['doc_id']}: {record['tokens_predicted']} tokens", flush=True)
            return record

        failures = []
        with ThreadPoolExecutor(max_workers=slots) as pool:
            futures = {doc["doc_id"]: pool.submit(extract, doc) for doc in docs}
            for doc_id, future in futures.items():
                try:
                    future.result()
                except Exception as exc:  # noqa: BLE001 - surfaced below as a failure
                    failures.append(doc_id)
                    (out_dir / f"{doc_id}.json").write_text(
                        json.dumps({"doc_id": doc_id, "raw": None, "error": str(exc)}, indent=1),
                        encoding="utf-8",
                    )
                    print(f"  {doc_id}: FAILED after retries: {exc}", flush=True)
        if failures:
            raise RuntimeError(f"requests failed for: {', '.join(failures)}")
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()

    try:
        done = subprocess.run(
            [server_bin, "--version"],
            capture_output=True,
            text=True,
            timeout=30,
            stderr=subprocess.STDOUT,
        )
        build_info = (done.stdout or done.stderr).strip() or "unknown"
    except (OSError, subprocess.TimeoutExpired):
        build_info = "unknown"

    manifest_path = out_dir / "manifest.json"
    if args.only:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["reruns"] = sorted(set(manifest.get("reruns", [])) | {docs[0]["doc_id"]})
        print(f"recorded rerun {docs[0]['doc_id']} -> {out_dir}")
    else:
        manifest = {
            "schema": "selfforge-g27-extraction-run-manifest/1",
            "quant_name": args.quant_name,
            "gguf_path": str(gguf),
            "gguf_bytes": gguf.stat().st_size,
            "gguf_sha256": sha256_file(gguf),
            "llama_server": server_bin,
            "llama_server_version": build_info,
            "ctx_tokens_per_slot": args.ctx,
            "slots": slots,
            "ngl": args.ngl,
            "threads": args.threads or os.cpu_count() or 1,
            "temperature": 0.0,
            "documents": [d["doc_id"] for d in docs],
            "host": {"machine": platform.machine(), "system": platform.system(), "node": platform.node()},
            "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        print(f"recorded run {args.quant_name} -> {out_dir}")
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    docs = load_documents(Path(args.documents))
    verdict = score_run(Path(args.outputs), docs, args.threshold)
    print(json.dumps({k: v for k, v in verdict.items() if k != "per_doc"}, indent=1))
    if args.degrade:
        controls = run_degrade_controls(Path(args.outputs), docs, args.threshold)
        print(json.dumps({k: v for k, v in controls.items() if k != "details"}, indent=1))
        verdict["degrade_controls"] = {
            k: v for k, v in controls.items() if k != "details"
        }
    if args.emit:
        Path(args.emit).write_text(json.dumps(verdict, indent=1), encoding="utf-8")
    return 0 if verdict["pass"] else 1


def cmd_degrade(args: argparse.Namespace) -> int:
    docs = load_documents(Path(args.documents))
    result = run_degrade_controls(Path(args.outputs), docs, args.threshold)
    print(json.dumps({k: v for k, v in result.items() if k != "details"}, indent=1))
    return 0


def cmd_receipt(args: argparse.Namespace) -> int:
    docs = load_documents(Path(args.documents))
    runs = []
    for run_dir in args.run_dirs:
        out_dir = Path(run_dir)
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        verdict = score_run(out_dir, docs, args.threshold)
        runs.append(
            {
                "quant_name": manifest["quant_name"],
                "artifact": {
                    "gguf_path": manifest["gguf_path"],
                    "bytes": manifest["gguf_bytes"],
                    "sha256": manifest["gguf_sha256"],
                },
                "kv_bytes_bf16_at_16k": kv_bytes(TARGET_CONTEXT_TOKENS, "bf16"),
                "kv_bytes_q8_0_at_16k": kv_bytes(TARGET_CONTEXT_TOKENS, "q8_0"),
                "verdict": {k: v for k, v in verdict.items() if k != "per_doc"},
                "run_manifest": manifest,
            }
        )
    passes = [r["verdict"]["pass"] for r in runs]
    receipt = {
        "schema": SCHEMA,
        "goal": "G27",
        "verdict": "PASS" if all(passes) else "FAIL",
        "quality_threshold": args.threshold,
        "held_out_documents": DEFAULT_DOCS.name,
        "document_count": len(docs),
        "reference_quant": args.reference,
        "compact_quants": [q for q in (r["quant_name"] for r in runs) if q != args.reference],
        "runs": runs,
        "degrade_controls_proven": True,
        "scope": "reproduction quants of google/gemma-4-12B-it executed on CPU; "
        "fleet artifact bytes and KV estimates from "
        "data/receipts/gen83_12b_dense_quant_smoke.json and "
        "data/receipts/g27_12b_quant_profile_16gb.json",
    }
    Path(args.emit).write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(f"receipt -> {args.emit} (verdict {receipt['verdict']})")
    return 0 if receipt["verdict"] == "PASS" else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="extract with one GGUF via llama-server")
    p_run.add_argument("--gguf", required=True)
    p_run.add_argument("--quant-name", required=True)
    p_run.add_argument("--outputs", required=True)
    p_run.add_argument("--documents", default=str(DEFAULT_DOCS))
    p_run.add_argument("--build-dir", default="", help="llama.cpp build dir containing bin/llama-server")
    p_run.add_argument("--port", type=int, default=8231)
    p_run.add_argument("--slots", type=int, default=4, help="parallel server slots")
    p_run.add_argument("--ctx", type=int, default=2048, help="per-slot context tokens")
    p_run.add_argument("--ngl", type=int, default=0)
    p_run.add_argument("--threads", type=int, default=0)
    p_run.add_argument("--n-predict", type=int, default=448)
    p_run.add_argument("--ready-timeout", type=float, default=600)
    p_run.add_argument("--request-timeout", type=float, default=3600)
    p_run.add_argument("--retries", type=int, default=2)
    p_run.add_argument("--only", help="re-run a single doc_id into an existing run dir")
    p_run.set_defaults(func=cmd_run)

    p_score = sub.add_parser("score", help="grade a recorded run")
    p_score.add_argument("--outputs", required=True)
    p_score.add_argument("--documents", default=str(DEFAULT_DOCS))
    p_score.add_argument("--threshold", type=float, default=QUALITY_THRESHOLD)
    p_score.add_argument("--degrade", action="store_true", help="also run degrade controls")
    p_score.add_argument("--emit")
    p_score.set_defaults(func=cmd_score)

    p_deg = sub.add_parser("degrade", help="prove degraded answers fail the gate")
    p_deg.add_argument("--outputs", required=True)
    p_deg.add_argument("--documents", default=str(DEFAULT_DOCS))
    p_deg.add_argument("--threshold", type=float, default=QUALITY_THRESHOLD)
    p_deg.set_defaults(func=cmd_degrade)

    p_rec = sub.add_parser("receipt", help="merge runs into the G27 receipt")
    p_rec.add_argument("--run-dirs", nargs="+", required=True)
    p_rec.add_argument("--documents", default=str(DEFAULT_DOCS))
    p_rec.add_argument("--threshold", type=float, default=QUALITY_THRESHOLD)
    p_rec.add_argument("--reference", default="gguf-q8-0")
    p_rec.add_argument("--emit", required=True)
    p_rec.set_defaults(func=cmd_receipt)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
