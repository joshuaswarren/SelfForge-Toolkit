#!/usr/bin/env python3
"""CI gate that verifies all 3 Gen-8.3 HF model repos are live with fact-only cards (G54).

Checks the three pinned Gen-8.3 Hugging Face model repositories:
  - joshua-swarren/selfforge-gen83-12B-dense   (12B-Dense)
  - joshua-swarren/selfforge-gen83-30B-dense   (30B-Dense)
  - joshua-swarren/selfforge-gen83-35B-A3B-moe (35B)

For each repository, the gate verifies:
  1. GET https://huggingface.co/api/models/<repo_id> returns HTTP 200 with
     id == <repo_id> and private == false (the repository exists and is live).
  2. GET https://huggingface.co/<repo_id>/raw/main/README.md returns HTTP 200
     UTF-8 text that passes the fact-only model-card schema gate in
     ``selfforge.model_card`` (zero YAML frontmatter, zero unlisted fields,
     zero banned prose/disclaimers/PR references, valid finite measurements).
  3. All three repositories are listed with their live probe evidence in a
     verified JSON receipt (schema ``selfforge-gen83-hf-repos-receipt/1``).

Usage:
    python3 scripts/gen83_hf_repos_gate.py check --strict --receipt-out receipt.json
    python3 scripts/gen83_hf_repos_gate.py check --base origin/main --receipt-out receipt.json
    python3 scripts/gen83_hf_repos_gate.py verify-receipt data/receipts/gen83_hf_repos_receipt.json
    python3 scripts/gen83_hf_repos_gate.py negative-control

Exit status: 0 passed (or honest pre-publish pending on an unrelated PR),
1 blocked/failed, 2 gate configuration or runtime error.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
from typing import Any, Iterator
import urllib.error
import urllib.parse
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfforge import model_card  # noqa: E402
from selfforge.distill_export import _no_duplicate_keys  # noqa: E402

CONFIG_SCHEMA = "gen83-hf-repos-ci/1"
RECEIPT_SCHEMA = "selfforge-gen83-hf-repos-receipt/1"
CONFIG_PATH = Path("configs") / "gen83-hf-repos.json"
DEFAULT_RECEIPT_PATH = Path("data") / "receipts" / "gen83_hf_repos_receipt.json"
HF_BASE_URL = "https://huggingface.co"
USER_AGENT = "SelfForge-Toolkit/gen83-hf-repos-gate"

# Pinned Gen-8.3 HF model repos in canonical order: (family, repo_id, card_model).
PINNED_REPOS: tuple[tuple[str, str, str], ...] = (
    ("12B-Dense", "joshua-swarren/selfforge-gen83-12B-dense", "12B-Dense"),
    ("30B-Dense", "joshua-swarren/selfforge-gen83-30B-dense", "30B-Dense"),
    ("35B-A3B", "joshua-swarren/selfforge-gen83-35B-A3B-moe", "35B"),
)

# Touching any of these paths on a PR requires all 3 HF repos to be live now.
PUBLISHING_SURFACE = ("data/receipts/gen83/", "docs/model_cards/gen8.3/")

_NONNEG_INT_RE = re.compile(r"0|[1-9][0-9]*")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_UTC_ISO_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")

# Test-only override for check() so unit tests can point at mock_hf_server.
_LIVE_BASE_URL_OVERRIDE: str | None = None


class GateError(ValueError):
    """The gate could not run (invalid config or broken git): exit 2."""


def _reject_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant not allowed: {token!r}")


def _strict_json_loads(text: str) -> Any:
    return json.loads(
        text,
        parse_constant=_reject_constant,
        object_pairs_hook=_no_duplicate_keys,
    )


def _pinned_path(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty repo-relative path")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{label} must stay inside the repository: {value!r}")
    return path.as_posix()


def load_config(text: str, where: str) -> dict[str, Any]:
    """Parse and validate configs/gen83-hf-repos.json against PINNED_REPOS."""
    data = _strict_json_loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"{where}: expected a JSON object")
    if data.get("schema") != CONFIG_SCHEMA:
        raise ValueError(f"{where}: expected schema {CONFIG_SCHEMA!r}")
    if data.get("hf_base_url") != HF_BASE_URL:
        raise ValueError(f"{where}: hf_base_url must stay pinned to {HF_BASE_URL!r}")
    receipt_rel = _pinned_path(data.get("receipt"), f"{where}.receipt")

    raw_repos = data.get("repos")
    expected_families = [family for family, _, _ in PINNED_REPOS]
    if not isinstance(raw_repos, dict) or set(raw_repos) != set(expected_families):
        raise ValueError(f"{where}: repos must pin exactly {expected_families}")

    repos: list[dict[str, str]] = []
    for family, want_repo_id, want_model in PINNED_REPOS:
        entry = raw_repos[family]
        if not isinstance(entry, dict):
            raise ValueError(f"{where}: repos.{family} must be an object")
        if entry.get("repo_id") != want_repo_id:
            raise ValueError(f"{where}: repos.{family}.repo_id must be {want_repo_id!r}")
        if entry.get("model") != want_model:
            raise ValueError(f"{where}: repos.{family}.model must be {want_model!r}")
        repos.append({"family": family, "repo_id": want_repo_id, "model": want_model})

    return {
        "schema": CONFIG_SCHEMA,
        "hf_base_url": HF_BASE_URL,
        "receipt": receipt_rel,
        "repos": repos,
    }


def _card_pattern(model: str) -> re.Pattern[str]:
    """Build an exact-match regex from selfforge.model_card.TEMPLATE."""
    architecture = "Mixture of experts" if model == "35B" else "Dense"
    parameters = model.split("-")[0]
    sentinel = {
        "model": model,
        "parameters": parameters,
        "architecture": architecture,
        "canary_n": model_card.CANARY_N,
        "candidate_score": "__SCORE__",
        "coding_canary": "__CANARY__",
        "prefix_leaks": "__LEAKS__",
    }
    escaped = re.escape(model_card.TEMPLATE.format(**sentinel))
    pattern = (
        escaped
        .replace("__SCORE__", r"(?P<candidate_score>[^\r\n|]+)")
        .replace("__CANARY__", r"(?P<coding_canary>[^\r\n/]+)")
        .replace("__LEAKS__", r"(?P<prefix_leaks>[^\r\n|]+)")
    )
    return re.compile(rf"\A{pattern}\Z")


def verify_live_card(text: str, model: str) -> tuple[dict[str, Any] | None, list[str]]:
    """Verify a fetched README.md against the fact-only model-card schema gate.

    Returns ``(json_facts, problems)``. ``problems`` is empty if and only if
    ``text`` (allowing at most one trailing newline) passes ``model_card.lint``,
    parses cleanly into finite canonical measurements, and byte-matches
    ``model_card.verify`` (which also enforces the pinned schema).
    """
    if model not in model_card.MODELS:
        raise ValueError(f"unsupported model {model!r}; expected one of {model_card.MODELS}")

    card = text.removesuffix("\n")
    problems = list(model_card.lint(card, model))
    match = _card_pattern(model).fullmatch(card)
    if match is None:
        problems.append("card does not match the fact-only model-card schema")
        return None, problems

    raw_score = match.group("candidate_score")
    raw_canary = match.group("coding_canary")
    raw_leaks = match.group("prefix_leaks")

    try:
        score = model_card.number_arg(raw_score)
        if str(score) != raw_score:
            raise ValueError("non-canonical candidate_score format")
    except ValueError as exc:
        problems.append(f"invalid candidate_score {raw_score!r}: {exc}")
        score = None

    if _NONNEG_INT_RE.fullmatch(raw_canary):
        canary: int | None = int(raw_canary)
        if not 0 <= canary <= model_card.CANARY_N:
            problems.append(f"coding_canary out of range 0..{model_card.CANARY_N}: {canary}")
            canary = None
    else:
        problems.append(f"invalid coding_canary {raw_canary!r}")
        canary = None

    if _NONNEG_INT_RE.fullmatch(raw_leaks):
        leaks: int | None = int(raw_leaks)
    else:
        problems.append(f"invalid prefix_leaks {raw_leaks!r}")
        leaks = None

    if problems or score is None or canary is None or leaks is None:
        return None, problems

    facts = model_card.facts_of({
        "model": model,
        "candidate_score": score,
        "coding_canary": canary,
        "prefix_leaks": leaks,
    })
    verify_problems = model_card.verify(card, model, facts)
    if verify_problems:
        return None, verify_problems

    json_facts = {
        "model": facts["model"],
        "parameters": facts["parameters"],
        "architecture": facts["architecture"],
        "candidate_score": str(facts["candidate_score"]),
        "coding_canary": facts["coding_canary"],
        "canary_n": facts["canary_n"],
        "prefix_leaks": facts["prefix_leaks"],
    }
    return json_facts, []


def _validate_base_url(base_url: str) -> str:
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme == "https" and parsed.netloc == "huggingface.co":
        return base_url.rstrip("/")
    if parsed.scheme == "http" and parsed.hostname == "127.0.0.1":
        return base_url.rstrip("/")
    raise GateError(f"refusing unsupported HF base URL: {base_url!r}")


def _http_get(url: str, timeout: float) -> tuple[int | None, bytes | None, str | None]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(), None
    except urllib.error.HTTPError as exc:
        return exc.code, None, f"HTTP {exc.code}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return None, None, str(exc)


def evaluate_repo(
    family: str,
    repo_id: str,
    model: str,
    *,
    base_url: str = HF_BASE_URL,
    recorded_base_url: str = HF_BASE_URL,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Probe one HF model repository and run the fact-only schema gate on README.md."""
    fetch_base = _validate_base_url(base_url)
    rec_base = recorded_base_url.rstrip("/")
    api_url = f"{fetch_base}/api/models/{repo_id}"
    card_fetch_url = f"{fetch_base}/{repo_id}/raw/main/README.md"
    repo_url = f"{rec_base}/{repo_id}"
    card_url = f"{rec_base}/{repo_id}/raw/main/README.md"

    exists = False
    public = False
    repo_sha: str | None = None
    card_http_status: int | None = None
    card_sha256: str | None = None
    schema_gate_passed = False
    facts: dict[str, Any] | None = None
    problems: list[str] = []

    api_status, api_bytes, api_err = _http_get(api_url, timeout)
    if api_status != 200 or api_bytes is None:
        detail = api_err or f"HTTP {api_status}"
        problems.append(f"HF repo not live: GET /api/models/{repo_id} returned {detail}")
    else:
        try:
            meta = _strict_json_loads(api_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            problems.append(f"HF API returned invalid JSON for {repo_id}: {exc}")
        else:
            if not isinstance(meta, dict):
                problems.append(f"HF API returned non-object metadata for {repo_id}")
            elif meta.get("id") != repo_id:
                problems.append(f"HF API repo id mismatch: expected {repo_id!r}, got {meta.get('id')!r}")
            else:
                exists = True
                raw_sha = meta.get("sha")
                repo_sha = raw_sha if isinstance(raw_sha, str) and raw_sha else None
                if meta.get("private") is False:
                    public = True
                else:
                    problems.append(f"HF repo {repo_id} is private or missing public flag")

    if exists and public:
        card_http_status, card_bytes, card_err = _http_get(card_fetch_url, timeout)
        if card_http_status != 200 or card_bytes is None:
            detail = card_err or f"HTTP {card_http_status}"
            problems.append(f"model card missing: GET /{repo_id}/raw/main/README.md returned {detail}")
        else:
            card_sha256 = sha256(card_bytes).hexdigest()
            try:
                card_text = card_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                problems.append(f"model card is not valid UTF-8: {exc}")
            else:
                facts, card_problems = verify_live_card(card_text, model)
                if card_problems:
                    problems.extend(card_problems)
                else:
                    schema_gate_passed = True

    passed = exists and public and schema_gate_passed and not problems
    return {
        "family": family,
        "model": model,
        "repo_id": repo_id,
        "repo_url": repo_url,
        "exists": exists,
        "public": public,
        "api_http_status": api_status,
        "repo_sha": repo_sha,
        "card_url": card_url,
        "card_http_status": card_http_status,
        "card_sha256": card_sha256,
        "schema_gate_passed": schema_gate_passed,
        "facts": facts,
        "problems": problems,
        "passed": passed,
    }


def evaluate_all_repos(
    *,
    base_url: str = HF_BASE_URL,
    recorded_base_url: str = HF_BASE_URL,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Probe all 3 Gen-8.3 HF model repos and assemble a structured receipt."""
    rows = [
        evaluate_repo(
            family,
            repo_id,
            model,
            base_url=base_url,
            recorded_base_url=recorded_base_url,
            timeout=timeout,
        )
        for family, repo_id, model in PINNED_REPOS
    ]
    all_live = all(r["exists"] and r["public"] for r in rows)
    all_schema_passed = all(r["schema_gate_passed"] for r in rows)
    passed = all(r["passed"] for r in rows)
    return {
        "schema": RECEIPT_SCHEMA,
        "goal": "G54",
        "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hf_base_url": recorded_base_url.rstrip("/"),
        "decision": "pass" if passed else "hold",
        "passed": passed,
        "all_live": all_live,
        "all_schema_passed": all_schema_passed,
        "failed_repos": [r["repo_id"] for r in rows if not r["passed"]],
        "repos": rows,
    }


def _verify_receipt_facts(facts: Any, model: str, prefix: str) -> list[str]:
    if not isinstance(facts, dict):
        return [f"{prefix}: facts must be an object when passed is true"]
    if set(facts) != model_card.FACT_FIELDS:
        return [f"{prefix}: facts must carry exactly {sorted(model_card.FACT_FIELDS)}"]
    try:
        score = model_card.number_arg(str(facts["candidate_score"]))
        rebuilt = model_card.facts_of({
            "model": facts["model"],
            "candidate_score": score,
            "coding_canary": facts["coding_canary"],
            "prefix_leaks": facts["prefix_leaks"],
        })
    except ValueError as exc:
        return [f"{prefix}: invalid facts: {exc}"]
    if rebuilt["model"] != model:
        return [f"{prefix}: facts.model mismatch"]
    if facts["parameters"] != rebuilt["parameters"] or facts["architecture"] != rebuilt["architecture"]:
        return [f"{prefix}: facts parameters/architecture mismatch"]
    if facts["canary_n"] != model_card.CANARY_N:
        return [f"{prefix}: facts.canary_n must be {model_card.CANARY_N}"]
    return []


def verify_receipt(data: Any) -> list[str]:
    """Validate receipt schema, pinned 3-repo listing, and internal consistency."""
    problems: list[str] = []
    if not isinstance(data, dict):
        return ["receipt must be a JSON object"]
    if data.get("schema") != RECEIPT_SCHEMA:
        problems.append(f"expected schema {RECEIPT_SCHEMA!r}, got {data.get('schema')!r}")
    if data.get("goal") != "G54":
        problems.append(f"expected goal 'G54', got {data.get('goal')!r}")
    if data.get("hf_base_url") != HF_BASE_URL:
        problems.append(f"hf_base_url must be {HF_BASE_URL!r}")
    checked_at = data.get("checked_at_utc")
    if not isinstance(checked_at, str) or not _UTC_ISO_RE.fullmatch(checked_at):
        problems.append(f"checked_at_utc must be YYYY-MM-DDTHH:MM:SSZ, got {checked_at!r}")

    repos = data.get("repos")
    if not isinstance(repos, list) or len(repos) != len(PINNED_REPOS):
        problems.append(f"repos must list all {len(PINNED_REPOS)} pinned Gen-8.3 HF repos")
        return problems

    for idx, (row, (want_family, want_repo_id, want_model)) in enumerate(zip(repos, PINNED_REPOS)):
        prefix = f"repos[{idx}]"
        if not isinstance(row, dict):
            problems.append(f"{prefix}: must be an object")
            continue
        if (row.get("family"), row.get("repo_id"), row.get("model")) != (want_family, want_repo_id, want_model):
            problems.append(f"{prefix}: must pin {(want_family, want_repo_id, want_model)!r}")
        if row.get("repo_url") != f"{HF_BASE_URL}/{want_repo_id}":
            problems.append(f"{prefix}: repo_url mismatch")
        if row.get("card_url") != f"{HF_BASE_URL}/{want_repo_id}/raw/main/README.md":
            problems.append(f"{prefix}: card_url mismatch")
        for flag in ("exists", "public", "schema_gate_passed", "passed"):
            if type(row.get(flag)) is not bool:
                problems.append(f"{prefix}.{flag} must be a bool")
        row_problems = row.get("problems")
        if not isinstance(row_problems, list) or not all(isinstance(p, str) and p for p in row_problems):
            problems.append(f"{prefix}.problems must be a list of non-empty strings")
            continue
        if row.get("passed") is True:
            if not (row.get("exists") is True and row.get("public") is True and row.get("schema_gate_passed") is True):
                problems.append(f"{prefix}: passed=true requires exists, public, and schema_gate_passed")
            if row.get("api_http_status") != 200 or row.get("card_http_status") != 200:
                problems.append(f"{prefix}: passed=true requires HTTP 200 for API and card")
            sha = row.get("card_sha256")
            if not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha):
                problems.append(f"{prefix}: passed=true requires 64-hex card_sha256")
            if row_problems:
                problems.append(f"{prefix}: passed=true cannot carry problems")
            problems.extend(_verify_receipt_facts(row.get("facts"), want_model, prefix))
        elif row.get("passed") is False and not row_problems:
            problems.append(f"{prefix}: passed=false must list at least one problem")

    if problems:
        return problems

    want_all_live = all(r["exists"] and r["public"] for r in repos)
    want_all_schema = all(r["schema_gate_passed"] for r in repos)
    want_passed = all(r["passed"] for r in repos)
    want_decision = "pass" if want_passed else "hold"
    want_failed = [r["repo_id"] for r in repos if not r["passed"]]

    if data.get("all_live") is not want_all_live:
        problems.append("all_live disagrees with repos")
    if data.get("all_schema_passed") is not want_all_schema:
        problems.append("all_schema_passed disagrees with repos")
    if data.get("passed") is not want_passed:
        problems.append("passed disagrees with repos")
    if data.get("decision") != want_decision:
        problems.append(f"decision must be {want_decision!r}")
    if data.get("failed_repos") != want_failed:
        problems.append("failed_repos disagrees with repos")
    return problems


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(("git", "-C", str(repo), *args), capture_output=True, text=True)
    if proc.returncode != 0:
        raise GateError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def _changed_paths(repo: Path, base: str) -> list[str]:
    if not base or set(base) == {"0"}:
        return []
    if subprocess.run(
        ("git", "-C", str(repo), "rev-parse", "--verify", f"{base}^{{commit}}"),
        capture_output=True,
    ).returncode != 0:
        return []
    out = _git(repo, "diff", "--name-only", f"{base}...HEAD")
    return [line for line in out.splitlines() if line]


def _write_summary(receipt: dict[str, Any], mode_note: str) -> None:
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    lines = [
        "### G54 Gen-8.3 HF model repos & fact-only card gate",
        "",
        f"Decision: **{receipt['decision']}** ({mode_note})",
        "",
        "| Family | HF repo | Live | Public | Schema gate | Card SHA-256 | Problems |",
        "| --- | --- | :---: | :---: | :---: | --- | --- |",
    ]
    for row in receipt["repos"]:
        sha_short = row["card_sha256"][:12] if row["card_sha256"] else "-"
        probs = "; ".join(row["problems"]) if row["problems"] else "none"
        lines.append(
            f"| {row['family']} | `{row['repo_id']}` | {row['exists']} | {row['public']} "
            f"| {row['schema_gate_passed']} | `{sha_short}` | {probs} |"
        )
    lines.append("")
    with open(summary_path, "a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


@contextmanager
def mock_hf_server(repo_map: dict[str, dict[str, Any]]) -> Iterator[str]:
    """Run a local loopback HTTP server mimicking HF model API + raw README.md."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            path = self.path
            if path.startswith("/api/models/"):
                repo_id = path[len("/api/models/"):]
                entry = repo_map.get(repo_id)
                if entry is None:
                    self._send(404, b'{"error":"Not found"}', "application/json")
                    return
                body = json.dumps(entry["api_body"]).encode("utf-8")
                self._send(entry.get("api_status", 200), body, "application/json")
                return
            if path.startswith("/") and path.endswith("/raw/main/README.md"):
                repo_id = path[1:-len("/raw/main/README.md")]
                entry = repo_map.get(repo_id)
                if entry is None:
                    self._send(404, b"Not found", "text/plain; charset=utf-8")
                    return
                card_body = entry.get("card_body", "")
                raw = card_body.encode("utf-8") if isinstance(card_body, str) else card_body
                self._send(entry.get("card_status", 200), raw, "text/plain; charset=utf-8")
                return
            self._send(404, b"Not found", "text/plain; charset=utf-8")

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def run_check(
    repo: Path,
    *,
    base: str,
    strict: bool,
    receipt_out: Path | None,
    timeout: float,
) -> int:
    try:
        cfg_file = repo / CONFIG_PATH
        if not cfg_file.is_file():
            raise GateError(f"{CONFIG_PATH} is missing")
        cfg = load_config(cfg_file.read_text(encoding="utf-8"), str(CONFIG_PATH))
    except (OSError, ValueError) as exc:
        raise GateError(str(exc)) from exc

    committed_claims_pass = False
    committed_path = repo / cfg["receipt"]
    if committed_path.is_file():
        try:
            committed = _strict_json_loads(committed_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"gen83_hf_repos_gate: unreadable committed receipt {committed_path}: {exc}", file=sys.stderr)
            return 1
        committed_problems = verify_receipt(committed)
        if committed_problems:
            for prob in committed_problems:
                print(f"gen83_hf_repos_gate: committed receipt invalid: {prob}", file=sys.stderr)
            return 1
        committed_claims_pass = committed["passed"] is True

    fetch_base = _LIVE_BASE_URL_OVERRIDE or cfg["hf_base_url"]
    receipt = evaluate_all_repos(
        base_url=fetch_base,
        recorded_base_url=cfg["hf_base_url"],
        timeout=timeout,
    )
    receipt_problems = verify_receipt(receipt)
    if receipt_problems:
        raise GateError(f"internal receipt validation failed: {receipt_problems}")

    if receipt_out is not None:
        receipt_out.parent.mkdir(parents=True, exist_ok=True)
        receipt_out.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(json.dumps(receipt, indent=2, allow_nan=False))

    changed = _changed_paths(repo, base)
    surface_changed = any(path.startswith(prefix) for path in changed for prefix in PUBLISHING_SURFACE)
    enforce_live = strict or not base or surface_changed or committed_claims_pass

    if receipt["passed"]:
        _write_summary(receipt, "all 3 HF repos live and passed fact-only schema gate")
        return 0

    if enforce_live:
        _write_summary(receipt, "BLOCKED: live HF repos gate failed")
        for row in receipt["repos"]:
            for prob in row["problems"]:
                print(f"gen83_hf_repos_gate: {row['repo_id']}: {prob}", file=sys.stderr)
        return 1

    _write_summary(receipt, "pending pre-publish (publishing surface untouched; live check failed)")
    print(
        "gen83_hf_repos_gate: pending pre-publish (publishing surface untouched; "
        f"failed repos: {', '.join(receipt['failed_repos'])})",
        file=sys.stderr,
    )
    return 0


def run_verify_receipt(path: Path) -> int:
    try:
        data = _strict_json_loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"gen83_hf_repos_gate: cannot read receipt {path}: {exc}", file=sys.stderr)
        return 2
    problems = verify_receipt(data)
    if problems:
        for prob in problems:
            print(f"gen83_hf_repos_gate: {prob}", file=sys.stderr)
        return 1
    print(json.dumps({"receipt": str(path), "valid": True, "decision": data["decision"], "passed": data["passed"]}))
    return 0


def _sample_card(model: str) -> str:
    facts = model_card.facts_of({
        "model": model,
        "candidate_score": Decimal("84.5"),
        "coding_canary": 49,
        "prefix_leaks": 0,
    })
    return model_card.render(facts)


def negative_control() -> int:
    """Exercise every gate rule end-to-end over a local loopback HTTP server."""
    base_repos = {
        repo_id: {
            "api_status": 200,
            "api_body": {"id": repo_id, "private": False, "sha": f"{idx:040x}"},
            "card_status": 200,
            "card_body": _sample_card(model) + "\n",
        }
        for idx, (_, repo_id, model) in enumerate(PINNED_REPOS, start=1)
    }

    cases: list[tuple[str, str | None, dict[str, Any], bool, str]] = [
        ("all-live-valid", None, {}, True, ""),
        ("missing-12b-404", "joshua-swarren/selfforge-gen83-12B-dense", {"api_status": 404}, False, "HTTP 404"),
        ("missing-30b-401", "joshua-swarren/selfforge-gen83-30B-dense", {"api_status": 401}, False, "HTTP 401"),
        (
            "private-35b",
            "joshua-swarren/selfforge-gen83-35B-A3B-moe",
            {"api_body": {"id": "joshua-swarren/selfforge-gen83-35B-A3B-moe", "private": True, "sha": "3" * 40}},
            False,
            "private",
        ),
        (
            "card-missing-404",
            "joshua-swarren/selfforge-gen83-12B-dense",
            {"card_status": 404, "card_body": "Not found"},
            False,
            "README.md returned HTTP 404",
        ),
        (
            "card-yaml-frontmatter",
            "joshua-swarren/selfforge-gen83-30B-dense",
            {"card_body": "---\nlicense: apache-2.0\n---\n" + _sample_card("30B-Dense")},
            False,
            "fact-only",
        ),
        (
            "card-extra-spec-bullet",
            "joshua-swarren/selfforge-gen83-12B-dense",
            {"card_body": _sample_card("12B-Dense").replace("\n\n## Measured benchmarks", "\n- License: Apache-2.0\n\n## Measured benchmarks")},
            False,
            "fact-only",
        ),
        (
            "card-extra-benchmark-row",
            "joshua-swarren/selfforge-gen83-35B-A3B-moe",
            {"card_body": _sample_card("35B").replace("\n\n## Usage", "\n| Extra | 1 |\n\n## Usage")},
            False,
            "fact-only",
        ),
        (
            "card-banned-disclaimer",
            "joshua-swarren/selfforge-gen83-30B-dense",
            {"card_body": _sample_card("30B-Dense") + "\n\nDisclaimer: experimental release."},
            False,
            "banned card text",
        ),
        (
            "card-placeholder",
            "joshua-swarren/selfforge-gen83-12B-dense",
            {"card_body": _sample_card("12B-Dense").replace("84.5", "{{candidate_score}}")},
            False,
            "candidate_score",
        ),
        (
            "card-wrong-model",
            "joshua-swarren/selfforge-gen83-12B-dense",
            {"card_body": _sample_card("30B-Dense")},
            False,
            "headings",
        ),
        (
            "card-invalid-canary",
            "joshua-swarren/selfforge-gen83-35B-A3B-moe",
            {"card_body": _sample_card("35B").replace("49/50", "51/50")},
            False,
            "coding_canary",
        ),
    ]

    failures: list[str] = []
    for name, target_repo, patch_entry, want_pass, want_substr in cases:
        repo_map = {k: dict(v) for k, v in base_repos.items()}
        if target_repo is not None:
            repo_map[target_repo].update(patch_entry)
        with mock_hf_server(repo_map) as base_url:
            receipt = evaluate_all_repos(base_url=base_url, recorded_base_url=HF_BASE_URL, timeout=5.0)
        receipt_errs = verify_receipt(receipt)
        all_probs = [p for row in receipt["repos"] for p in row["problems"]]
        ok = (
            not receipt_errs
            and receipt["passed"] is want_pass
            and (not want_substr or any(want_substr in p for p in all_probs))
        )
        if not ok:
            failures.append(f"{name}: passed={receipt['passed']} receipt_errs={receipt_errs} problems={all_probs}")
            print(f"FAIL {name}: passed={receipt['passed']} problems={all_probs}")
        else:
            print(f"ok {name}: decision={receipt['decision']}")

    # Receipt-tampering control: claiming pass when a repo failed must be rejected.
    broken_map = {k: dict(v) for k, v in base_repos.items()}
    broken_map["joshua-swarren/selfforge-gen83-12B-dense"]["api_status"] = 401
    with mock_hf_server(broken_map) as base_url:
        forged = evaluate_all_repos(base_url=base_url, recorded_base_url=HF_BASE_URL, timeout=5.0)
    forged["passed"] = True
    forged["decision"] = "pass"
    if not verify_receipt(forged):
        failures.append("receipt-tampered-pass: verify_receipt failed to reject forged pass")
        print("FAIL receipt-tampered-pass")
    else:
        print("ok receipt-tampered-pass: rejected")

    if failures:
        print(f"gen83_hf_repos_gate: negative-control found {len(failures)} failure(s)", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="probe all 3 Gen-8.3 HF repos live and verify fact-only cards")
    check.add_argument("--repo", type=Path, default=Path.cwd(), help="repository root (default: cwd)")
    check.add_argument("--base", default="", help="git base ref for PR diff-scoping (empty: strict)")
    check.add_argument("--strict", action="store_true", help="require all 3 HF repos live and valid regardless of diff")
    check.add_argument("--receipt-out", type=Path, default=None, help="write the JSON receipt to this path")
    check.add_argument("--timeout", type=float, default=15.0, help="HTTP timeout in seconds (default: 15)")

    verify_cmd = sub.add_parser("verify-receipt", help="verify a Gen-8.3 HF repos receipt file")
    verify_cmd.add_argument("receipt", type=Path, help="path to receipt JSON file")

    sub.add_parser("negative-control", help="run loopback HTTP controls for every gate rule")

    args = parser.parse_args(argv)
    try:
        if args.command == "negative-control":
            return negative_control()
        if args.command == "verify-receipt":
            return run_verify_receipt(args.receipt)
        return run_check(
            args.repo,
            base=args.base,
            strict=args.strict,
            receipt_out=args.receipt_out,
            timeout=args.timeout,
        )
    except GateError as exc:
        print(f"gen83_hf_repos_gate: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
