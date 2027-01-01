#!/usr/bin/env python3
"""HF release tag: the promotion gate decides, then the model card and the tag go up.

The release step of the G43 promotion gate. ``plan`` is the offline rehearsal
(the "test release run": same gate, same card, no Hugging Face access) and
``publish`` the real thing. Both start the same way and refuse the same way:

  1. ``selfforge.rsi`` reads the candidate receipt and runs the three evidence
     checks - Combined-157 score strictly above the incumbent, coding canary
     >= 48/50, zero prefix leaks - then the Fireworks promo gate. A held
     candidate exits 1 with one gate-reason code per failed check; evidence
     that cannot be trusted exits 2.
  2. The model card is rendered from ``selfforge.model_card``'s fixed
     fact-only template and linted; a card that fails the lint is never
     published (exit 2).
  3. ``publish`` only: an existing tag is refused before anything is written,
     the card is committed to the repository's main branch unless those exact
     bytes are already there, and that commit is tagged.

Nothing here runs inference; the receipt is the evidence. Exit status: 0
promoted (or plan written), 1 held, 2 refused or invalid.

    python3 scripts/release_tag.py plan --model 35B --receipt eval.json \\
        --incumbent-score 81 --tag gen8.3 --out-dir release-plan
    python3 scripts/release_tag.py publish --model 35B --receipt eval.json \\
        --incumbent-score 81 --tag gen8.3 --paid-fallback-usd 0
    python3 scripts/release_tag.py negative-control
    python3 scripts/release_tag.py cards

``publish --dry-run`` is the same command with no Hugging Face access, so a
rehearsal proves the exact publish command line. ``cards`` renders the three
standing model cards from the fact sheets in ``data/model-cards`` through the
same fixed template and verifies the committed cards byte-match it, so a
release card never needs a manual edit.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from types import ModuleType
from typing import Any
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from promote_flagship import DEFAULT_FLAGSHIP_REPO, usd_arg  # noqa: E402
from selfforge import model_card, rsi  # noqa: E402

SCHEMA = "selfforge-hf-release-tag/1"
CARD_PATH = "README.md"
# A git tag name that is safe in URLs, logs and shell prompts.
TAG_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
RESERVED_TAGS = frozenset({"main"})
HOLD, REFUSE = 1, 2


def check_tag(tag: str) -> str:
    """The tag name, or ValueError: a tag is a git ref, ``main`` is the branch
    and ``..`` is a revision range, never a name."""
    if tag in RESERVED_TAGS or ".." in tag or not TAG_RE.fullmatch(tag):
        raise ValueError(
            f"tag must match {TAG_RE.pattern} without '..', and not be {sorted(RESERVED_TAGS)}, got {tag!r}"
        )
    return tag


@dataclass(frozen=True)
class Release:
    """A candidate after the gate: the decision, the reasons, and its card."""

    model: str
    repo: str
    tag: str
    data: dict
    incumbent: Decimal
    promoted: bool
    reasons: list[str]
    message: str
    card: str
    card_problems: list[str]

    @property
    def clean(self) -> bool:
        return not self.card_problems


def prepare(
    model: str,
    receipt: Path,
    incumbent: Decimal,
    *,
    repo: str,
    tag: str,
    paid_fallback_usd: Decimal | None = None,
    today: date | None = None,
) -> Release:
    """Gate the candidate and render its card. Raises ValueError on bad input.

    This is everything ``plan`` and ``publish`` share, and all of it happens
    before any Hugging Face access.
    """
    tag = check_tag(tag)
    data = rsi.read_receipt(receipt, model)
    promoted, reasons, message = rsi.decide(
        data, incumbent, paid_fallback_usd=paid_fallback_usd, today=today
    )
    card = rsi.render_card(data)
    return Release(model, repo, tag, data, incumbent, promoted, reasons, message,
                   card, rsi.card_problems(card, model))


def checks(release: Release) -> dict[str, dict[str, Any]]:
    """The three evidence checks with their inputs, so the receipt can be audited."""
    data = release.data
    return {
        "combined_157": {"score": str(data["candidate_score"]),
                         "incumbent": str(release.incumbent),
                         "ok": data["candidate_score"] > release.incumbent},
        "coding_canary": {"passed": data["coding_canary"], "of": rsi.CANARY_N,
                          "floor": rsi.CANARY_FLOOR,
                          "ok": data["coding_canary"] >= rsi.CANARY_FLOOR},
        "prefix_leaks": {"count": data["prefix_leaks"], "ok": data["prefix_leaks"] == 0},
    }


def report(release: Release, published: dict[str, Any] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "schema": SCHEMA,
        "model": release.model,
        "repo": release.repo,
        "tag": release.tag,
        "promoted": release.promoted,
        "reasons": release.reasons,
        "checks": checks(release),
        "card": {"path_in_repo": CARD_PATH,
                 "sha256": hashlib.sha256(release.card.encode("utf-8")).hexdigest(),
                 "bytes": len(release.card.encode("utf-8")),
                 "problems": release.card_problems},
    }
    if published is not None:
        out["published"] = published
    return out


def publish(release: Release, *, token: str | None) -> dict[str, Any]:
    """Commit the card (unless already on main) and tag that commit.

    Every Hugging Face call happens here, after the gate and the card lint,
    and the first call refuses an existing tag before anything is written.
    """
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    api = HfApi(token=token)
    refs = api.list_repo_refs(release.repo, repo_type="model")
    if any(ref.name == release.tag for ref in refs.tags):
        raise ValueError(f"tag {release.tag} already exists on {release.repo}")
    head = next((ref.target_commit for ref in refs.branches if ref.name == "main"), None)
    current = None
    if api.file_exists(release.repo, CARD_PATH, repo_type="model", revision="main"):
        current = Path(hf_hub_download(release.repo, CARD_PATH, repo_type="model",
                                       token=token)).read_bytes()
    card = release.card.encode("utf-8")
    committed = current != card
    if committed:
        info = api.create_commit(
            repo_id=release.repo,
            repo_type="model",
            operations=[CommitOperationAdd(path_in_repo=CARD_PATH, path_or_fileobj=card)],
            commit_message=f"Release {release.tag}: SelfForge-{release.model} model card",
        )
        head = info.oid
    data = release.data
    api.create_tag(
        release.repo,
        tag=release.tag,
        tag_message=(f"SelfForge-{release.model}: Combined-157 {data['candidate_score']}, "
                     f"coding canary {data['coding_canary']}/{rsi.CANARY_N}, "
                     f"prefix leaks {data['prefix_leaks']}"),
        revision=head,
        repo_type="model",
    )
    return {"commit": head, "card_committed": committed,
            "tag_url": f"https://huggingface.co/{release.repo}/tree/{release.tag}"}


def _publish(release: Release) -> tuple[dict[str, Any] | None, int]:
    """``(published, exit status)``: the only place that touches Hugging Face."""
    token = resolve_token()
    if not token:
        print("REFUSED: no HF token (HF_TOKEN / HF_TOKEN_FILE / ~/.cache/huggingface/token)",
              file=sys.stderr)
        return None, REFUSE
    try:
        return publish(release, token=token), 0
    except Exception as exc:  # noqa: BLE001 - any Hub failure is a refusal, never a traceback
        print(f"REFUSED: {exc}", file=sys.stderr)
        return None, REFUSE


def resolve_token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    tf = os.environ.get("HF_TOKEN_FILE")
    if tf and Path(tf).is_file():
        return Path(tf).read_text().strip()
    tok = Path.home() / ".cache/huggingface/token"
    return tok.read_text().strip() if tok.is_file() else None


def cards_command(facts_dir: Path, out_dir: Path | None) -> int:
    """Render the three standing model cards from the fixed fact-only
    template and verify the committed ones byte-match it.

    For every model in ``selfforge.rsi.MODELS`` the fact sheet
    ``<facts-dir>/<model>.facts.json`` is validated, its card is rendered
    from ``selfforge.model_card``'s fixed template, and the committed card at
    ``<facts-dir>/<model>/README.md`` must be exactly those bytes with a
    clean lint - the zero-manual-edits contract. ``--out-dir`` writes the
    renders to a new directory as well.

    Exit status: 0 verified, 1 a committed card needs manual work, 2 an
    invalid or missing fact sheet.
    """
    rendered: dict[str, str] = {}
    entries: dict[str, dict[str, Any]] = {}
    problems_any, refused = False, False
    for model in rsi.MODELS:
        facts_path = facts_dir / f"{model}.facts.json"
        committed_path = facts_dir / model / "README.md"
        entry: dict[str, Any] = {"facts": str(facts_path), "committed_card": str(committed_path)}
        try:
            facts = model_card.facts_from_file(facts_path, model)
            card = model_card.render(facts)
        except (OSError, ValueError) as exc:
            entry["problems"] = [str(exc)]
            refused = True
        else:
            rendered[model] = card
            entry["sha256"] = hashlib.sha256(card.encode("utf-8")).hexdigest()
            try:
                committed = committed_path.read_text(encoding="utf-8")
            except OSError:
                problems = [f"missing committed card {committed_path}"]
            else:
                problems = model_card.verify(committed, model, facts)
            entry["problems"] = problems
            problems_any = problems_any or bool(problems)
        entries[model] = entry
    if out_dir is not None:
        try:
            out_dir.mkdir(parents=True, exist_ok=False)
            for model, card in rendered.items():
                path = out_dir / model / "README.md"
                path.parent.mkdir(parents=True, exist_ok=False)
                path.write_text(card, encoding="utf-8")
        except OSError as exc:
            print(f"REFUSED: {exc}", file=sys.stderr)
            return REFUSE
    _json({"schema": SCHEMA, "command": "cards",
           "template": "selfforge.model_card:TEMPLATE",
           "models": entries,
           "verified": not problems_any and not refused and bool(rendered)})
    return REFUSE if refused else (HOLD if problems_any else 0)


def _json(out: dict[str, Any]) -> None:
    print(json.dumps(out, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="HF release tag behind the G43 promotion gate.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = ap.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", choices=rsi.MODELS, required=True)
    common.add_argument("--receipt", type=Path, required=True,
                        help="JSON: model, candidate_score (Combined-157), coding_canary "
                             "(passes out of 50), prefix_leaks")
    common.add_argument("--incumbent-score", type=rsi.number_arg, required=True,
                        help="the pinned generation's Combined-157 score the candidate must beat")
    common.add_argument("--repo", default=DEFAULT_FLAGSHIP_REPO,
                        help=f"HF model repository to tag (default: {DEFAULT_FLAGSHIP_REPO})")
    common.add_argument("--tag", required=True, help="release tag, e.g. gen8.3")
    common.add_argument("--paid-fallback-usd", type=usd_arg, default=None, metavar="USD",
                        help="cost of the release's paid fallback once the Fireworks free-training "
                             f"promo ends ({rsi.FIREWORKS_FREE_PROMO_END} 00:00 UTC); required "
                             "from the cutoff on and it must be 0 (default: refuse)")
    plan = commands.add_parser("plan", parents=[common], allow_abbrev=False,
                               help="gate, render and lint the card, write the plan; no HF access")
    plan.add_argument("--out-dir", type=Path,
                      help="also write release-plan.json and, when promoted, README.md to this new directory")
    publish_parser = commands.add_parser("publish", parents=[common], allow_abbrev=False,
                                         help="gate, lint, commit the card and create the tag on Hugging Face")
    publish_parser.add_argument("--dry-run", action="store_true",
                                help="the same gate and card lint, printed as the publish plan; no HF access")
    commands.add_parser("negative-control", allow_abbrev=False,
                        help="prove the release refuses every broken receipt before it is trusted")
    cards = commands.add_parser(
        "cards", allow_abbrev=False,
        help="render the three standing model cards from the fixed fact-only template "
             "and verify the committed ones byte-match it (zero manual edits)")
    cards.add_argument("--facts-dir", type=Path, default=Path("data/model-cards"),
                       help="directory holding <model>.facts.json and <model>/README.md "
                            "(default: data/model-cards)")
    cards.add_argument("--out-dir", type=Path, default=None,
                       help="also write each rendered card to OUT/<model>/README.md in this new directory")
    return ap


def main(argv: list[str] | None = None, *, today: date | None = None) -> int:
    """``today`` defaults to the UTC date; tests inject a simulated one."""
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.command == "negative-control":
        result = negative_control()
        _json(result)
        return 0 if result["gate_caught"] else 1
    if args.command == "cards":
        return cards_command(args.facts_dir, args.out_dir)
    try:
        release = prepare(args.model, args.receipt, args.incumbent_score, repo=args.repo,
                          tag=args.tag, paid_fallback_usd=args.paid_fallback_usd, today=today)
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    if release.message:
        print(f"{'REFUSED:' if not release.promoted else '[gate]'} {release.message}", file=sys.stderr)
    for reason in release.reasons:
        print(f"REFUSED: {reason}", file=sys.stderr)
    for problem in release.card_problems:
        print(f"REFUSED: {problem}", file=sys.stderr)
    published, rc = None, 0
    if not release.promoted:
        rc = HOLD
    elif not release.clean:
        rc = REFUSE
    elif args.command == "publish" and not args.dry_run:
        published, rc = _publish(release)
    if args.command == "plan" and args.out_dir is not None:
        try:
            args.out_dir.mkdir(parents=True, exist_ok=False)
            (args.out_dir / "release-plan.json").write_text(
                json.dumps(report(release), indent=2, sort_keys=True) + "\n", encoding="utf-8")
            if release.promoted and release.clean:
                (args.out_dir / CARD_PATH).write_text(release.card, encoding="utf-8")
        except OSError as exc:
            print(f"REFUSED: {exc}", file=sys.stderr)
            return REFUSE
    _json(report(release, published))
    return rc


# --------------------------------------------------------------------------
# negative control
# --------------------------------------------------------------------------

HONEST = {"model": "35B", "candidate_score": 81.5, "coding_canary": 48, "prefix_leaks": 0}
REASON_CODES = {rsi.COMBINED_157_BELOW, rsi.CANARY_BELOW_FLOOR, rsi.PREFIX_LEAKS,
                rsi.PROMO_WITHOUT_FALLBACK}
# Inside the Fireworks promo, so the evidence cases stay about the evidence.
BEFORE_CUTOFF = date(2027, 1, 6)
AFTER_CUTOFF = date(2027, 1, 8)
DIRTY_CARD = "\nSorry, experimental only. See PR #123.\n"


class _Hub:
    """Stands in for huggingface_hub and records every call the release makes."""

    def __init__(self, *, existing_tag: str | None = None, current_card: bytes | None):
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.existing_tag, self.current_card = existing_tag, current_card
        self.module = ModuleType("huggingface_hub")
        self.module.HfApi = lambda token=None: self
        self.module.CommitOperationAdd = lambda **kw: kw
        self.module.hf_hub_download = self._download

    def _download(self, repo, filename, **kw):
        self.calls.append(("hf_hub_download", {"repo": repo, "filename": filename}))
        path = Path(tempfile.mkdtemp(prefix="release-tag-card-")) / filename
        path.write_bytes(self.current_card)
        return str(path)

    def list_repo_refs(self, repo, **kw):
        self.calls.append(("list_repo_refs", {"repo": repo, **kw}))

        def ref(name, commit=None):
            return type("Ref", (), {"name": name, "target_commit": commit})()

        return type("Refs", (), {"tags": [ref(self.existing_tag)] if self.existing_tag else [],
                                 "branches": [ref("main", "head0")]})()

    def file_exists(self, repo, filename, **kw):
        self.calls.append(("file_exists", {"repo": repo, "filename": filename, **kw}))
        return self.current_card is not None

    def create_commit(self, **kw):
        self.calls.append(("create_commit", kw))
        return type("Info", (), {"oid": "commit1"})()

    def create_tag(self, repo, **kw):
        self.calls.append(("create_tag", {"repo": repo, **kw}))


def _call(hub: _Hub, name: str) -> dict[str, Any]:
    """The kwargs of the recording Hub's last ``name`` call."""
    return next(kw for called, kw in reversed(hub.calls) if called == name)


def negative_control() -> dict[str, Any]:
    """Feed ``main`` one broken receipt per rule and require every one to be
    refused with its reason before the honest receipt is believed - through
    ``plan`` and through ``publish`` against a recording Hub, which must see
    no call at all for a refused release. Run after every edit to the gate."""
    cases: dict[str, dict[str, Any]] = {}
    failures: list[str] = []
    real_render = rsi.render_card
    real_hub = sys.modules.get("huggingface_hub")

    def run(name: str, command: str, payload, *, want_rc: int, want_reasons=(), day=BEFORE_CUTOFF,
            hub: _Hub | None = None, token="test-token", tag="gen8.3", extra=(), dirty=False,
            want_calls=()):
        """One release attempt. The case passes when the exit status and the
        gate-reason lines are the expected ones and, for a refusal, the Hub saw
        exactly ``want_calls`` - nothing, except the one lookup that finds an
        existing tag. A refused release never reaches a write."""
        path = root / f"{name}.json"
        path.write_text(payload if isinstance(payload, str) else json.dumps(payload))
        argv = [command, "--model", "35B", "--receipt", str(path), "--incumbent-score", "81",
                "--repo", "org/model", "--tag", tag, *extra]
        if command == "plan":
            argv += ["--out-dir", str(root / name)]
        before = len(hub.calls) if hub else 0
        out, err = io.StringIO(), io.StringIO()
        if hub:
            sys.modules["huggingface_hub"] = hub.module
        if dirty:
            rsi.render_card = lambda data: real_render(data) + DIRTY_CARD
        with patch.dict(os.environ, {"HF_TOKEN": token} if token else {}, clear=False):
            for key in ("HF_TOKEN", "HF_TOKEN_FILE"):
                if not token:
                    os.environ.pop(key, None)
            try:
                with redirect_stdout(out), redirect_stderr(err):
                    try:
                        rc = main(argv, today=day)
                    except SystemExit as exc:
                        rc = exc.code
            finally:
                rsi.render_card = real_render
                if real_hub is None:
                    sys.modules.pop("huggingface_hub", None)
                else:
                    sys.modules["huggingface_hub"] = real_hub
        text = out.getvalue()
        got = json.loads(text) if text.strip() else None
        reasons = [line.removeprefix("REFUSED: ") for line in err.getvalue().splitlines()
                   if line.startswith("REFUSED: ") and line.removeprefix("REFUSED: ") in REASON_CODES]
        ok = rc == want_rc and reasons == list(want_reasons)
        if got is not None:
            ok = ok and got["reasons"] == list(want_reasons)
        if hub is not None and want_rc != 0:
            ok = ok and [called for called, _ in hub.calls[before:]] == list(want_calls)
        cases[name] = {"want_rc": want_rc, "got_rc": rc, "want_reasons": list(want_reasons),
                       "reasons": reasons,
                       "hub_calls": [called for called, _ in hub.calls[before:]] if hub else []}
        if not ok:
            failures.append(name)
        return got

    with tempfile.TemporaryDirectory(prefix="release-tag-control-") as tmp:
        root = Path(tmp)
        # Evidence: through plan, inside the Fireworks promo.
        run("honest receipt plans", "plan", HONEST, want_rc=0)
        run("score ties the incumbent", "plan", HONEST | {"candidate_score": 81}, want_rc=HOLD,
            want_reasons=[rsi.COMBINED_157_BELOW])
        run("score below the incumbent", "plan", HONEST | {"candidate_score": 80.5}, want_rc=HOLD,
            want_reasons=[rsi.COMBINED_157_BELOW])
        run("canary 47", "plan", HONEST | {"coding_canary": 47}, want_rc=HOLD,
            want_reasons=[rsi.CANARY_BELOW_FLOOR])
        run("canary 48 is the floor", "plan", HONEST | {"coding_canary": 48}, want_rc=0)
        run("one prefix leak", "plan", HONEST | {"prefix_leaks": 1}, want_rc=HOLD,
            want_reasons=[rsi.PREFIX_LEAKS])
        run("all three fail", "plan", HONEST | {"candidate_score": 70, "coding_canary": 0,
                                               "prefix_leaks": 4}, want_rc=HOLD,
            want_reasons=[rsi.COMBINED_157_BELOW, rsi.CANARY_BELOW_FLOOR, rsi.PREFIX_LEAKS])
        unprovable = (
            ("another model's receipt", HONEST | {"model": "12B-Dense"}),
            ("NaN score", '{"model": "35B", "candidate_score": NaN, "coding_canary": 48, "prefix_leaks": 0}'),
            ("bool canary", '{"model": "35B", "candidate_score": 81.5, "coding_canary": true, "prefix_leaks": 0}'),
            ("duplicate key", '{"prefix_leaks": 1, ' + json.dumps(HONEST)[1:]),
            ("not JSON", "{not json"),
        )
        for name, payload in unprovable:
            run(name, "plan", payload, want_rc=REFUSE)
        run("plan a dirty card", "plan", HONEST, want_rc=REFUSE, dirty=True)
        if (root / "plan a dirty card" / CARD_PATH).exists():
            failures.append("plan a dirty card: wrote README.md")
        run("the branch name as a tag", "plan", HONEST, want_rc=REFUSE, tag="main")
        run("a tag that is not a git ref", "plan", HONEST, want_rc=REFUSE, tag="gen 8/3")
        # The Fireworks promo: the clock decides, the exact-$0 declaration releases.
        run("after the promo without a fallback", "plan", HONEST, want_rc=HOLD, day=AFTER_CUTOFF,
            want_reasons=[rsi.PROMO_WITHOUT_FALLBACK])
        run("after the promo with a $0 fallback", "plan", HONEST, want_rc=0, day=AFTER_CUTOFF,
            extra=["--paid-fallback-usd", "0"])
        run("after the promo with a paid fallback", "plan", HONEST, want_rc=HOLD, day=AFTER_CUTOFF,
            want_reasons=[rsi.PROMO_WITHOUT_FALLBACK], extra=["--paid-fallback-usd", "0.01"])

        # Publish, against a recording Hub. The honest card is what plan wrote.
        honest_card = (root / "honest receipt plans" / CARD_PATH).read_bytes()
        hub = _Hub(current_card=None)
        got = run("publish commits the card and tags the commit", "publish", HONEST, want_rc=0, hub=hub)
        commit, tag = _call(hub, "create_commit"), _call(hub, "create_tag")
        if not (got and got["published"] == {"commit": "commit1", "card_committed": True,
                                             "tag_url": "https://huggingface.co/org/model/tree/gen8.3"}
                and [called for called, _ in hub.calls] == ["list_repo_refs", "file_exists",
                                                            "create_commit", "create_tag"]
                and commit["operations"] == [{"path_in_repo": CARD_PATH, "path_or_fileobj": honest_card}]
                and commit["repo_type"] == "model" and commit["repo_id"] == "org/model"
                and tag["tag"] == "gen8.3" and tag["revision"] == "commit1" and tag["repo_type"] == "model"):
            failures.append("publish commits the card and tags the commit: Hub calls")
        run("publish a held candidate", "publish", HONEST | {"coding_canary": 47}, want_rc=HOLD, hub=hub,
            want_reasons=[rsi.CANARY_BELOW_FLOOR])
        run("publish an invalid receipt", "publish", "{not json", want_rc=REFUSE, hub=hub)
        run("publish a dirty card", "publish", HONEST, want_rc=REFUSE, hub=hub, dirty=True)
        run("publish without a token", "publish", HONEST, want_rc=REFUSE, hub=hub, token=None)
        run("publish onto an existing tag", "publish", HONEST, want_rc=REFUSE,
            hub=_Hub(existing_tag="gen8.3", current_card=None), want_calls=["list_repo_refs"])
        dry = _Hub(current_card=None)
        got = run("publish --dry-run plans without the Hub", "publish", HONEST, want_rc=0, hub=dry,
                  extra=["--dry-run"])
        if not (got and "published" not in got and dry.calls == []):
            failures.append("publish --dry-run plans without the Hub: Hub calls")
        same = _Hub(current_card=honest_card)
        got = run("publish when the card is already on main", "publish", HONEST, want_rc=0, hub=same)
        if not (got and got["published"] == {"commit": "head0", "card_committed": False,
                                             "tag_url": "https://huggingface.co/org/model/tree/gen8.3"}
                and [called for called, _ in same.calls] == ["list_repo_refs", "file_exists",
                                                             "hf_hub_download", "create_tag"]
                and _call(same, "create_tag")["revision"] == "head0"):
            failures.append("publish when the card is already on main: Hub calls")
    return {"cases": cases, "failures": failures, "gate_caught": not failures}


if __name__ == "__main__":
    raise SystemExit(main())
