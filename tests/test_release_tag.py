"""The G43 HF release tag: the promotion gate decides, then the card and the tag go up.

Covers scripts/release_tag.py (plan / publish / negative-control against a
recording Hub) and the workflow that drives it (.github/workflows/
g43-hf-release-tag.yml), whose gate and release steps are run verbatim and
whose release ``if`` is evaluated against each gate outcome.
"""
from datetime import date
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import types

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import release_tag as rt  # noqa: E402
from selfforge import rsi  # noqa: E402

WORKFLOW = ROOT / ".github" / "workflows" / "g43-hf-release-tag.yml"
HOME_REPO = "joshuaswarren/SelfForge-Toolkit"
HONEST = {"model": "35B", "candidate_score": 81.5, "coding_canary": 48, "prefix_leaks": 0}
CARD = rsi.render_card(HONEST | {"candidate_score": Decimal("81.5")})
# Inside the Fireworks free-training promo; the CLI tests pin the clock here.
BEFORE_PROMO = date(2027, 1, 6)
AFTER_PROMO = date(2027, 1, 8)
HOLD, REFUSE = rt.HOLD, rt.REFUSE


@pytest.fixture
def receipt(tmp_path):
    path = tmp_path / "eval.json"
    path.write_text(json.dumps(HONEST))
    return path


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """Stand in for huggingface_hub; records every call and never touches the network."""
    calls: list[tuple[str, dict]] = []
    state = {"tags": [], "card": None, "fail": None, "token": None}

    class HfApi:
        def __init__(self, token=None):
            state["token"] = token

        def list_repo_refs(self, repo, **kw):
            calls.append(("list_repo_refs", {"repo": repo, **kw}))
            return types.SimpleNamespace(
                tags=[types.SimpleNamespace(name=t) for t in state["tags"]],
                branches=[types.SimpleNamespace(name="main", target_commit="head0")])

        def file_exists(self, repo, filename, **kw):
            calls.append(("file_exists", {"repo": repo, "filename": filename, **kw}))
            return state["card"] is not None

        def create_commit(self, **kw):
            calls.append(("create_commit", kw))
            if state["fail"] == "create_commit":
                raise OSError("hub down")
            return types.SimpleNamespace(oid="commit1")

        def create_tag(self, repo, **kw):
            calls.append(("create_tag", {"repo": repo, **kw}))
            if state["fail"] == "create_tag":
                raise OSError("hub down")

    def download(repo, filename, **kw):
        calls.append(("hf_hub_download", {"repo": repo, "filename": filename}))
        path = tmp_path / "current" / filename
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(state["card"])
        return str(path)

    module = types.ModuleType("huggingface_hub")
    module.HfApi = HfApi
    module.CommitOperationAdd = lambda **kw: kw
    module.hf_hub_download = download
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    monkeypatch.setenv("HF_TOKEN", "test-token")
    monkeypatch.delenv("HF_TOKEN_FILE", raising=False)
    return types.SimpleNamespace(calls=calls, state=state)


def names(hub):
    return [n for n, _ in hub.calls]


def prepare(receipt, paid_fallback_usd=None, *, today=BEFORE_PROMO):
    return rt.prepare("35B", receipt, Decimal("81"), repo="org/model", tag="gen8.3",
                      paid_fallback_usd=paid_fallback_usd, today=today)


# ---------------------------------------------------------------------------
# the decision: gate, then card lint, all of it offline
# ---------------------------------------------------------------------------

def test_prepare_promotes_only_when_all_three_checks_pass(receipt):
    release = prepare(receipt)
    assert release.promoted and release.reasons == [] and release.clean
    assert release.card == CARD
    report = rt.report(release)
    assert report["schema"] == rt.SCHEMA and report["promoted"] is True
    assert report["checks"] == {
        "combined_157": {"score": "81.5", "incumbent": "81", "ok": True},
        "coding_canary": {"passed": 48, "of": 50, "floor": 48, "ok": True},
        "prefix_leaks": {"count": 0, "ok": True},
    }
    assert report["card"] == {"path_in_repo": "README.md", "problems": [],
                              "sha256": hashlib.sha256(CARD.encode()).hexdigest(),
                              "bytes": len(CARD.encode())}
    assert "published" not in report


@pytest.mark.parametrize("change, reasons, failing", [
    ({"candidate_score": 81}, [rsi.COMBINED_157_BELOW], ["combined_157"]),   # a tie is not a promotion
    ({"candidate_score": 80.5}, [rsi.COMBINED_157_BELOW], ["combined_157"]),
    ({"coding_canary": 47}, [rsi.CANARY_BELOW_FLOOR], ["coding_canary"]),
    ({"prefix_leaks": 1}, [rsi.PREFIX_LEAKS], ["prefix_leaks"]),
    ({"candidate_score": 70, "coding_canary": 0, "prefix_leaks": 4},
     [rsi.COMBINED_157_BELOW, rsi.CANARY_BELOW_FLOOR, rsi.PREFIX_LEAKS],
     ["combined_157", "coding_canary", "prefix_leaks"]),
])
def test_each_failed_check_is_its_own_reason(receipt, change, reasons, failing):
    receipt.write_text(json.dumps(HONEST | change))
    release = prepare(receipt)
    assert release.promoted is False and release.reasons == reasons
    assert release.clean  # the hold is about the evidence; the card is still the honest one
    checks = rt.report(release)["checks"]
    assert [k for k in checks if not checks[k]["ok"]] == failing


def test_canary_floor_is_48_of_50(receipt):
    for canary, promoted in ((48, True), (49, True), (50, True), (47, False)):
        receipt.write_text(json.dumps(HONEST | {"coding_canary": canary}))
        assert prepare(receipt).promoted is promoted


def test_fireworks_promo_applies_after_the_evidence(receipt):
    held = prepare(receipt, today=AFTER_PROMO)
    assert held.reasons == [rsi.PROMO_WITHOUT_FALLBACK]
    assert "the release needs a $0 paid fallback" in held.message
    zero = prepare(receipt, Decimal("0"), today=AFTER_PROMO)
    assert zero.promoted and zero.reasons == [] and "paid fallback declared at $0" in zero.message
    paid = prepare(receipt, Decimal("0.01"), today=AFTER_PROMO)
    assert paid.promoted is False and paid.reasons == [rsi.PROMO_WITHOUT_FALLBACK]
    # evidence that fails is held before the promo is consulted
    receipt.write_text(json.dumps(HONEST | {"coding_canary": 47}))
    both = prepare(receipt, today=AFTER_PROMO)
    assert both.reasons == [rsi.CANARY_BELOW_FLOOR] and both.message == ""


BAD_RECEIPTS = [
    json.dumps(HONEST | {"model": "12B-Dense"}),                                # another model's receipt
    '{"model": "35B", "candidate_score": NaN, "coding_canary": 48, "prefix_leaks": 0}',
    '{"model": "35B", "candidate_score": true, "coding_canary": 48, "prefix_leaks": 0}',
    '{"model": "35B", "candidate_score": 81.5, "coding_canary": 48.0, "prefix_leaks": 0}',
    '{"model": "35B", "candidate_score": 81.5, "coding_canary": 51, "prefix_leaks": 0}',
    '{"model": "35B", "candidate_score": 81.5, "coding_canary": 48, "canary_n": 49, "prefix_leaks": 0}',
    '{"model": "35B", "candidate_score": 81.5, "coding_canary": 48, "prefix_leaks": -1}',
    '{"model": "35B", "candidate_score": 81.5, "coding_canary": 48}',
    '{"prefix_leaks": 1, ' + json.dumps(HONEST)[1:],                                              # duplicate key
    "{not json", "[]", "",
]


def test_unprovable_evidence_is_refused_not_decided(receipt, capsys):
    for payload in BAD_RECEIPTS:
        receipt.write_text(payload)
        with pytest.raises(SystemExit) as exc:
            rt.main([*plan_args(receipt)], today=BEFORE_PROMO)
        assert exc.value.code == REFUSE, payload
        assert not capsys.readouterr().out, payload
    assert not (receipt.parent / "plan").exists()


@pytest.mark.parametrize("tag", ["main", "gen 8/3", "", "-gen", ".hidden", "a" * 129, "gen..8", "refs/x"])
def test_tag_must_be_a_safe_git_ref(receipt, capsys, tag):
    with pytest.raises(SystemExit) as exc:
        rt.main([*plan_args(receipt, tag)], today=BEFORE_PROMO)
    assert exc.value.code == REFUSE and not capsys.readouterr().out


@pytest.mark.parametrize("score", ["NaN", "inf", "-Infinity", "81_0", "abc", ""])
def test_incumbent_score_must_be_a_finite_number(receipt, score):
    with pytest.raises(SystemExit) as exc:
        rt.main(["plan", "--model", "35B", "--receipt", str(receipt), "--incumbent-score", score,
                 "--tag", "gen8.3"], today=BEFORE_PROMO)
    assert exc.value.code == REFUSE


@pytest.mark.parametrize("args", [
    [], ["plan"], ["publish"],
    ["plan", "--model", "35B", "--receipt", "eval.json"],                       # no incumbent, no tag
    ["plan", "--model", "35B", "--receipt", "eval.json", "--incumbent-score", "81", "--tag", "gen8.3",
     "--mod", "35B"],
    ["plan", "--model", "35B", "--receipt", "eval.json", "--incumbent-score", "81", "--tag", "gen8.3",
     "--paid-fallback-usd", "1e-999"],
])
def test_cli_requires_complete_explicit_arguments(receipt, monkeypatch, args):
    monkeypatch.chdir(receipt.parent)
    with pytest.raises(SystemExit) as exc:
        rt.main(args, today=BEFORE_PROMO)
    assert exc.value.code == 2


# ---------------------------------------------------------------------------
# a clean card: the fixed sections from the validated measurements, nothing else
# ---------------------------------------------------------------------------

def test_the_published_card_is_the_linted_render(receipt):
    release = prepare(receipt)
    assert rsi.card_problems(release.card, "35B") == []
    assert "| Candidate score | 81.5 |" in release.card and "| Coding canary | 48/50 |" in release.card
    assert "| Prefix leaks | 0 |" in release.card and "notes" not in release.card.lower()


@pytest.mark.parametrize("text", [
    CARD + "\nSorry, experimental only. See PR #123.\n",
    CARD + "\n## Limitations\n",
    "# SelfForge-12B-Dense\n" + CARD.split("\n", 1)[1],
    CARD.replace("## Usage", "## Usage\n\nHowever, no guarantees.", 1),
    CARD.replace("## Measured benchmarks", "", 1),
])
def test_card_lint_refuses_anything_beyond_the_measurements(text):
    assert rsi.card_problems(text, "35B")


def test_a_dirty_card_is_never_published(receipt, hub, monkeypatch, capsys):
    monkeypatch.setattr(rsi, "render_card", lambda data: CARD + "\nSorry, experimental only.\n")
    assert publish(receipt) == REFUSE
    captured = capsys.readouterr()
    assert "REFUSED: banned card text: 'Sorry'" in captured.err
    assert json.loads(captured.out)["card"]["problems"] == ["banned card text: 'Sorry'"]
    assert hub.calls == []


# ---------------------------------------------------------------------------
# plan: the test release run - same gate, same card, no Hugging Face access
# ---------------------------------------------------------------------------

def plan_args(receipt, tag="gen8.3", *extra):
    return ["plan", "--model", "35B", "--receipt", str(receipt), "--incumbent-score", "81",
            "--tag", tag, "--out-dir", str(receipt.parent / "plan"), *extra]


def test_plan_writes_exactly_what_would_be_published(receipt, capsys, hub):
    assert rt.main([*plan_args(receipt), "--repo", "org/model"], today=BEFORE_PROMO) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["promoted"] is True and "published" not in report
    assert report["repo"] == "org/model" and report["tag"] == "gen8.3"
    out = receipt.parent / "plan"
    assert sorted(p.name for p in out.iterdir()) == ["README.md", "release-plan.json"]
    assert json.loads((out / "release-plan.json").read_text()) == report
    assert (out / "README.md").read_text() == CARD
    assert hub.calls == []


def test_plan_of_a_held_candidate_writes_the_decision_and_no_card(receipt, capsys, hub):
    receipt.write_text(json.dumps(HONEST | {"prefix_leaks": 2}))
    assert rt.main(plan_args(receipt), today=BEFORE_PROMO) == HOLD
    captured = capsys.readouterr()
    assert captured.err == "REFUSED: prefix_leaks_present\n"
    report = json.loads(captured.out)
    assert report["promoted"] is False and report["reasons"] == [rsi.PREFIX_LEAKS]
    assert report["repo"] == rt.DEFAULT_FLAGSHIP_REPO  # the flagship repo unless told otherwise
    out = receipt.parent / "plan"
    assert sorted(p.name for p in out.iterdir()) == ["release-plan.json"]
    assert hub.calls == []


def test_plan_without_out_dir_prints_the_plan_only(receipt, capsys):
    argv = ["plan", "--model", "35B", "--receipt", str(receipt), "--incumbent-score", "81", "--tag", "gen8.3"]
    assert rt.main(argv, today=BEFORE_PROMO) == 0
    assert json.loads(capsys.readouterr().out)["promoted"] is True
    assert sorted(p.name for p in receipt.parent.iterdir()) == ["eval.json"]


def test_plan_refuses_an_existing_out_dir(receipt, capsys):
    out = receipt.parent / "plan"
    out.mkdir()
    (out / "stale.json").write_text("{}")
    assert rt.main(plan_args(receipt), today=BEFORE_PROMO) == REFUSE
    assert "REFUSED:" in capsys.readouterr().err
    assert [p.name for p in out.iterdir()] == ["stale.json"]


# ---------------------------------------------------------------------------
# publish: the only place that touches Hugging Face, after the gate and the lint
# ---------------------------------------------------------------------------

def publish_args(receipt, *extra):
    return ["publish", "--model", "35B", "--receipt", str(receipt), "--incumbent-score", "81",
            "--repo", "org/model", "--tag", "gen8.3", *extra]


def publish(receipt, *extra, today=BEFORE_PROMO):
    return rt.main(publish_args(receipt, *extra), today=today)


def test_publish_commits_the_card_and_tags_that_commit(receipt, hub, capsys):
    assert publish(receipt) == 0
    assert names(hub) == ["list_repo_refs", "file_exists", "create_commit", "create_tag"]
    refs, exists, commit, tag = (kw for _, kw in hub.calls)
    assert refs == {"repo": "org/model", "repo_type": "model"}
    assert exists["revision"] == "main"
    assert commit["repo_id"] == "org/model" and commit["repo_type"] == "model"
    assert commit["operations"] == [{"path_in_repo": "README.md", "path_or_fileobj": CARD.encode()}]
    assert commit["commit_message"] == "Release gen8.3: SelfForge-35B model card"
    assert tag == {"repo": "org/model", "tag": "gen8.3", "repo_type": "model", "revision": "commit1",
                   "tag_message": "SelfForge-35B: Combined-157 81.5, coding canary 48/50, prefix leaks 0"}
    assert hub.state["token"] == "test-token"
    report = json.loads(capsys.readouterr().out)
    assert report["promoted"] is True
    assert report["published"] == {"commit": "commit1", "card_committed": True,
                                   "tag_url": "https://huggingface.co/org/model/tree/gen8.3"}


def test_publish_tags_the_head_when_the_card_is_already_there(receipt, hub, capsys):
    hub.state["card"] = CARD.encode()
    assert publish(receipt) == 0
    assert names(hub) == ["list_repo_refs", "file_exists", "hf_hub_download", "create_tag"]
    assert hub.calls[-1][1]["revision"] == "head0"
    assert json.loads(capsys.readouterr().out)["published"]["card_committed"] is False


def test_publish_recommits_when_the_card_on_main_differs(receipt, hub):
    hub.state["card"] = b"# SelfForge-35B\n\nan older card\n"
    assert publish(receipt) == 0
    assert names(hub) == ["list_repo_refs", "file_exists", "hf_hub_download", "create_commit", "create_tag"]
    assert hub.calls[-1][1]["revision"] == "commit1"


@pytest.mark.parametrize("change", [{"candidate_score": 81}, {"coding_canary": 47}, {"prefix_leaks": 1}])
def test_publish_a_held_candidate_touches_nothing(receipt, hub, capsys, change):
    receipt.write_text(json.dumps(HONEST | change))
    assert publish(receipt) == HOLD
    captured = capsys.readouterr()
    assert json.loads(captured.out)["promoted"] is False and "published" not in captured.out
    assert captured.err.startswith("REFUSED: ") and hub.calls == []


@pytest.mark.parametrize("payload", BAD_RECEIPTS)
def test_publish_unprovable_evidence_touches_nothing(receipt, hub, capsys, payload):
    receipt.write_text(payload)
    with pytest.raises(SystemExit) as exc:
        publish(receipt)
    assert exc.value.code == REFUSE and hub.calls == [] and not capsys.readouterr().out


def test_publish_after_the_promo_needs_the_zero_fallback(receipt, hub, capsys):
    assert publish(receipt, today=AFTER_PROMO) == HOLD
    captured = capsys.readouterr()
    assert captured.err.startswith("REFUSED: Fireworks free-training promo ended")
    assert json.loads(captured.out)["reasons"] == [rsi.PROMO_WITHOUT_FALLBACK]
    assert hub.calls == []
    assert publish(receipt, "--paid-fallback-usd", "0", today=AFTER_PROMO) == 0
    assert names(hub) == ["list_repo_refs", "file_exists", "create_commit", "create_tag"]
    assert capsys.readouterr().err == "[gate] Fireworks free-training promo ended at the 2027-01-07 00:00 UTC cutoff: paid fallback declared at $0\n"


def test_publish_an_existing_tag_is_refused_before_anything_is_written(receipt, hub, capsys):
    hub.state["tags"] = ["gen8.3"]
    assert publish(receipt) == REFUSE
    captured = capsys.readouterr()
    assert captured.err == "REFUSED: tag gen8.3 already exists on org/model\n"
    assert json.loads(captured.out)["promoted"] is True  # the evidence passed; the tag was taken
    assert names(hub) == ["list_repo_refs"]


def test_a_hub_failure_is_a_refusal_not_a_traceback(receipt, hub, capsys):
    hub.state["fail"] = "create_commit"
    assert publish(receipt) == REFUSE
    captured = capsys.readouterr()
    assert captured.err == "REFUSED: hub down\n"
    assert "published" not in captured.out
    assert names(hub) == ["list_repo_refs", "file_exists", "create_commit"]


def test_a_failed_tag_retries_without_a_second_commit(receipt, hub, capsys):
    """The card commit lands, the tag call fails: the retry finds the card on
    main and only tags - the release is idempotent across a Hub hiccup."""
    hub.state["fail"] = "create_tag"
    assert publish(receipt) == REFUSE
    assert capsys.readouterr().err == "REFUSED: hub down\n"
    hub.state["fail"], hub.state["card"] = None, CARD.encode()  # the first commit did land
    assert publish(receipt) == 0
    assert names(hub) == ["list_repo_refs", "file_exists", "create_commit", "create_tag",
                          "list_repo_refs", "file_exists", "hf_hub_download", "create_tag"]
    assert hub.calls[-1][1]["revision"] == "head0"
    assert json.loads(capsys.readouterr().out)["published"]["card_committed"] is False


def test_publish_without_a_token_is_refused(receipt, hub, monkeypatch, capsys):
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setenv("HOME", str(receipt.parent / "nohome"))
    assert publish(receipt) == REFUSE
    assert "REFUSED: no HF token" in capsys.readouterr().err
    assert hub.calls == []


def test_publish_dry_run_is_the_publish_command_without_the_hub(receipt, hub, capsys):
    assert publish(receipt, "--dry-run", today=AFTER_PROMO) == HOLD  # still the real gate
    assert json.loads(capsys.readouterr().out)["reasons"] == [rsi.PROMO_WITHOUT_FALLBACK]
    assert publish(receipt, "--dry-run", "--paid-fallback-usd", "0", today=AFTER_PROMO) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["promoted"] is True and "published" not in report
    assert hub.calls == []


# ---------------------------------------------------------------------------
# negative control: the release is only trusted once it has refused every
# broken receipt, and the control itself notices a broken gate
# ---------------------------------------------------------------------------

def test_negative_control_passes(capsys):
    assert rt.main(["negative-control"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["gate_caught"] is True and result["failures"] == []
    assert len(result["cases"]) >= 25
    cases = result["cases"]
    assert cases["honest receipt plans"]["got_rc"] == 0
    assert cases["publish a held candidate"]["hub_calls"] == []
    assert cases["publish commits the card and tags the commit"]["hub_calls"] == [
        "list_repo_refs", "file_exists", "create_commit", "create_tag"]


@pytest.mark.parametrize("break_gate, failing_case", [
    (lambda: setattr(rsi, "CANARY_FLOOR", 0), "canary 47"),
    (lambda: setattr(rsi, "card_problems", lambda text, model: []), "publish a dirty card"),
])
def test_negative_control_notices_a_broken_gate(capsys, break_gate, failing_case):
    """If the gate stops refusing, the control fails - which is the point of running it."""
    floor, lint = rsi.CANARY_FLOOR, rsi.card_problems
    break_gate()
    try:
        assert rt.main(["negative-control"]) == 1
    finally:
        rsi.CANARY_FLOOR, rsi.card_problems = floor, lint
    result = json.loads(capsys.readouterr().out)
    assert result["gate_caught"] is False and failing_case in result["failures"]


# ---------------------------------------------------------------------------
# the workflow: the gate job's promoted output is the only thing that triggers the release
# ---------------------------------------------------------------------------

INPUTS = {"model": "35B", "tag": "gen8.3", "incumbent_score": "81", "receipt": json.dumps(HONEST),
          "paid_fallback_usd": "0", "dry_run": True}


def _workflow():
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _triggers(wf):
    return wf.get("on", wf.get(True))  # PyYAML reads the YAML-1.1 key `on` as True


def _step(job, name):
    return next(s for s in job["steps"] if s.get("name") == name)


def _operand(token, ctx):
    if token[:1] in "'\"" and token[-1:] == token[:1]:
        return token[1:-1]
    assert token in ctx, f"unknown operand {token!r}"
    return ctx[token]


def _evaluate_if(expr, ctx):
    """The job-level ``if:``: comparisons joined by &&."""
    expr = expr.strip()
    if expr.startswith("${{") and expr.endswith("}}"):
        expr = expr[3:-2].strip()
    assert "||" not in expr and "!" not in expr, expr
    result = True
    for clause in expr.split("&&"):
        clause = clause.strip()
        for op in ("==", "!="):
            if op in clause:
                lhs, rhs = (s.strip() for s in clause.split(op, 1))
                same = _operand(lhs, ctx) == _operand(rhs, ctx)
                result = result and (same if op == "==" else not same)
                break
        else:
            raise AssertionError(f"unsupported if-clause {clause!r}")
    return result


def _release_runs(wf, *, gate_result, promoted, repository):
    ctx = {"needs.gate.result": gate_result, "needs.gate.outputs.promoted": promoted,
           "github.repository": repository}
    return _evaluate_if(wf["jobs"]["release"]["if"], ctx)


def _workflow_env(inputs):
    """The workflow-level env block, each variable resolved to the input it carries."""
    out = {}
    for key, value in _workflow()["env"].items():
        expr = str(value)
        assert expr.startswith("${{ inputs.") and expr.endswith(" }}"), (key, expr)
        out[key] = str(inputs[expr[len("${{ inputs."):-len(" }}")]])
    return out


def _step_env(step, inputs):
    out = {}
    for key, value in step.get("env", {}).items():
        value = str(value)
        for name, given in inputs.items():
            value = value.replace("${{ inputs." + name + " }}", str(given))
        value = value.replace("${{ secrets.HF_TOKEN }}", "secret-marker")
        assert "${{" not in value, (key, value)
        out[key] = value
    return out


def _step_runs(step, inputs):
    """Whether the step's ``if`` lets it run for these inputs (the forms this workflow uses)."""
    cond = step.get("if", "")
    if cond in ("", "always()"):
        return True
    assert cond in ("inputs.dry_run == true", "inputs.dry_run != true"), cond
    return (inputs["dry_run"] is True) == (cond == "inputs.dry_run == true")


def _run_steps(tmp_path, steps, inputs, *, stop_after=None, extra_env=None):
    """Run the ``run`` steps exactly as written (bash -eo pipefail, repo cwd)
    with the runner environment pointed at tmp_path. Returns {name: proc}, GITHUB_OUTPUT.

    The pip install step is skipped: it is the runner's environment, not the release."""
    runner_temp = tmp_path / "runner_temp"
    runner_temp.mkdir(parents=True)
    github_output = tmp_path / "github_output"
    env = {"PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}", "HOME": str(tmp_path),
           "LANG": "C.UTF-8", "RUNNER_TEMP": str(runner_temp), "GITHUB_OUTPUT": str(github_output),
           "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"), **_workflow_env(inputs), **(extra_env or {})}
    procs = {}
    for step in steps:
        if "run" not in step or "pip install" in step["run"] or not _step_runs(step, inputs):
            continue
        proc = subprocess.run(["bash", "-eo", "pipefail", "-c", step["run"]], cwd=ROOT,
                              env={**env, **_step_env(step, inputs)}, capture_output=True, text=True)
        procs[step["name"]] = proc
        if proc.returncode != 0 or step["name"] == stop_after:
            break
    outputs = dict(line.split("=", 1) for line in github_output.read_text().splitlines() if "=" in line) \
        if github_output.exists() else {}
    return procs, outputs


GATE_CASES = [
    (HONEST, "true", []),
    (HONEST | {"candidate_score": 81}, "false", [rsi.COMBINED_157_BELOW]),
    (HONEST | {"coding_canary": 47}, "false", [rsi.CANARY_BELOW_FLOOR]),
    (HONEST | {"prefix_leaks": 1}, "false", [rsi.PREFIX_LEAKS]),
]


@pytest.mark.parametrize("candidate, want_promoted, want_reasons", GATE_CASES,
                         ids=["all three hold", "combined-157 ties", "canary 47", "prefix leak"])
def test_gate_job_releases_only_a_promoted_candidate(tmp_path, candidate, want_promoted, want_reasons):
    """The gate job's steps run verbatim over the receipt: negative-control, then
    the gate, whose output is the only thing the release job's if listens to."""
    inputs = INPUTS | {"receipt": json.dumps(candidate)}
    procs, outputs = _run_steps(tmp_path, _workflow()["jobs"]["gate"]["steps"], inputs,
                                stop_after="G43 promotion gate")
    run = procs["G43 promotion gate"]
    assert run.returncode == 0, run.stderr  # held is a decision, not a failure
    assert outputs == {"promoted": want_promoted}
    release_dir = tmp_path / "runner_temp" / "release"
    plan = json.loads((release_dir / "release-plan.json").read_text())
    assert plan["reasons"] == want_reasons and plan["promoted"] is (want_promoted == "true")
    assert plan["card"]["problems"] == []
    assert (release_dir / "README.md").exists() is (want_promoted == "true")
    for reason in want_reasons:
        assert f"REFUSED: {reason}" in run.stderr
    wf = _workflow()
    assert _release_runs(wf, gate_result="success", promoted=outputs["promoted"],
                         repository=HOME_REPO) is (want_promoted == "true")
    # a fork never releases, whatever the gate said
    assert _release_runs(wf, gate_result="success", promoted="true", repository="fork/SelfForge-Toolkit") is False
    # the output alone is not enough: the gate job must also have succeeded
    assert _release_runs(wf, gate_result="failure", promoted="true", repository=HOME_REPO) is False
    assert _release_runs(wf, gate_result="success", promoted="false", repository=HOME_REPO) is False


@pytest.mark.parametrize("text", ["{not json", "", json.dumps(HONEST | {"coding_canary": 51}), "[]"])
def test_unprovable_receipt_fails_the_gate_job_and_never_releases(tmp_path, text):
    procs, outputs = _run_steps(tmp_path, _workflow()["jobs"]["gate"]["steps"], INPUTS | {"receipt": text},
                                stop_after="G43 promotion gate")
    assert procs["G43 promotion gate"].returncode == REFUSE
    assert outputs == {"promoted": "false"}
    assert not (tmp_path / "runner_temp" / "release").exists()
    assert _release_runs(_workflow(), gate_result="failure", promoted="false", repository=HOME_REPO) is False


def test_release_job_rehearsal_is_the_publish_command_without_hf(tmp_path, monkeypatch):
    """With dry_run the release job runs the publish command plus --dry-run over the
    same bytes: the same gate, the card rendered, and no Hugging Face access."""
    monkeypatch.setenv("HF_TOKEN", "must-not-be-used")  # the child env does not inherit it
    job = _workflow()["jobs"]["release"]
    procs, _ = _run_steps(tmp_path, job["steps"], INPUTS)
    assert [n for n in procs] == ["The fixed template renders all three model cards with zero manual edits",
                                  "Write the candidate receipt", "Rehearse the release (dry run)", "Release summary"]
    run = procs["Rehearse the release (dry run)"]
    assert run.returncode == 0, run.stderr
    report = json.loads(run.stdout)
    assert report["promoted"] is True and "published" not in report
    assert report["card"]["sha256"] == hashlib.sha256(CARD.encode()).hexdigest()
    assert json.loads((tmp_path / "runner_temp" / "release.json").read_text()) == report
    rehearsal, real = _step(job, "Rehearse the release (dry run)")["run"], _step(job, "Publish the model card and create the tag")["run"]
    assert rehearsal.replace(" --dry-run \\", " \\") == real


def report_published(run):
    return json.loads(run.stdout)["published"]


FAKE_HUB = '''
import json, os, pathlib
_LOG = pathlib.Path(os.environ["RUNNER_TEMP"]) / "hub_calls.json"
def _record(name, kw):
    log = json.loads(_LOG.read_text()) if _LOG.exists() else []
    log.append([name, kw])
    _LOG.write_text(json.dumps(log, default=str))
class Ref:
    def __init__(self, name, target_commit=None):
        self.name, self.target_commit = name, target_commit
class HfApi:
    def __init__(self, token=None):
        _record("HfApi", {"token": token})
    def list_repo_refs(self, repo, **kw):
        _record("list_repo_refs", {"repo": repo, **kw})
        return type("Refs", (), {"tags": [], "branches": [Ref("main", "head0")]})()
    def file_exists(self, repo, filename, **kw):
        _record("file_exists", {"repo": repo, "filename": filename, **kw})
        return False
    def create_commit(self, **kw):
        _record("create_commit", kw)
        return type("Info", (), {"oid": "commit1"})()
    def create_tag(self, repo, **kw):
        _record("create_tag", {"repo": repo, **kw})
def CommitOperationAdd(**kw):
    return kw
def hf_hub_download(*args, **kw):
    raise AssertionError("no card on main in this rehearsal")
'''


def test_release_job_publish_step_tags_the_card_through_the_hub(tmp_path):
    """The real publish step, verbatim, against a recording huggingface_hub: the
    gate runs again, the card is the commit payload and the tag binds to that commit."""
    (tmp_path / "fakemod").mkdir()
    (tmp_path / "fakemod" / "huggingface_hub.py").write_text(FAKE_HUB)
    procs, _ = _run_steps(tmp_path, _workflow()["jobs"]["release"]["steps"], INPUTS | {"dry_run": False},
                          extra_env={"PYTHONPATH": str(tmp_path / "fakemod")})
    assert [n for n in procs] == ["The fixed template renders all three model cards with zero manual edits",
                                  "Write the candidate receipt", "Publish the model card and create the tag",
                                  "Release summary"]
    run = procs["Publish the model card and create the tag"]
    assert run.returncode == 0, run.stderr
    assert json.loads((tmp_path / "runner_temp" / "release.json").read_text())["published"] == report_published(run)
    assert (tmp_path / "summary").read_text() == run.stdout  # the step summary shows the release
    calls = json.loads((tmp_path / "runner_temp" / "hub_calls.json").read_text())
    assert [name for name, _ in calls] == [
        "HfApi", "list_repo_refs", "file_exists", "create_commit", "create_tag"]
    assert calls[0][1] == {"token": "secret-marker"}  # the secret reaches publish and nothing else
    commit, tag = calls[3][1], calls[4][1]
    assert commit["operations"] == [{"path_in_repo": "README.md", "path_or_fileobj": str(CARD.encode())}]
    assert commit["repo_id"] == "joshuaswarren/SelfForge-35B"  # the release tags the flagship repo
    assert tag["tag"] == "gen8.3" and tag["revision"] == "commit1" and tag["repo_type"] == "model"
    report = json.loads(run.stdout)
    assert report["published"]["commit"] == "commit1"
    assert report["published"]["tag_url"] == "https://huggingface.co/joshuaswarren/SelfForge-35B/tree/gen8.3"


def test_release_workflow_shape():
    wf = _workflow()
    triggers = _triggers(wf)
    # never a pull_request or push: the release job holds HF_TOKEN, and the gate decides what releases
    assert set(triggers) == {"workflow_dispatch", "workflow_call"}
    for trigger in triggers.values():
        inputs = trigger["inputs"]
        assert {k: inputs[k]["required"] for k in ("model", "tag", "incumbent_score", "receipt")} == {
            k: True for k in ("model", "tag", "incumbent_score", "receipt")}
        assert inputs["paid_fallback_usd"]["required"] is False
        assert inputs["dry_run"]["required"] is False
    assert triggers["workflow_dispatch"]["inputs"]["dry_run"]["default"] is True  # rehearse by default
    assert triggers["workflow_dispatch"]["inputs"]["model"]["options"] == list(rsi.MODELS)
    assert wf["permissions"] == {"contents": "read"}
    assert wf["concurrency"]["cancel-in-progress"] is False

    gate_job, release = wf["jobs"]["gate"], wf["jobs"]["release"]
    assert release["needs"] == "gate"
    assert gate_job["outputs"] == {"promoted": "${{ steps.gate.outputs.promoted }}"}
    # every input reaches bash through the workflow env; no run script interpolates ${{ }}
    assert set(_workflow_env(INPUTS)) == {"RELEASE_MODEL", "RELEASE_TAG", "RELEASE_INCUMBENT_SCORE",
                                         "RELEASE_RECEIPT_JSON", "RELEASE_PAID_FALLBACK_USD"}
    for job in (gate_job, release):
        for step in job["steps"]:
            assert "${{" not in step.get("run", ""), step
            if str(step.get("uses", "")).startswith("actions/checkout"):
                assert step["with"] == {"persist-credentials": False}
        assert job["runs-on"] == "ubuntu-latest" and job["timeout-minutes"] <= 15
        assert "permissions" not in job  # inherits contents: read; only publish maps a secret

    write = _step(gate_job, "Write the candidate receipt")
    assert write["run"] == 'printf \'%s\' "$RELEASE_RECEIPT_JSON" > "$RUNNER_TEMP/receipt.json"'
    assert _step(gate_job, "The release must catch every broken receipt before it decides")["run"] == \
        "python3 scripts/release_tag.py negative-control"
    gate = next(s for s in gate_job["steps"] if s.get("id") == "gate")
    assert "release_tag.py plan" in gate["run"] and "$GITHUB_OUTPUT" in gate["run"]
    assert '1) echo "promoted=false" >> "$GITHUB_OUTPUT" ;;' in gate["run"]  # held is a decision
    upload = next(s for s in gate_job["steps"] if "upload-artifact" in s.get("uses", ""))
    assert upload["if"] == "always()" and upload["with"]["path"] == "${{ runner.temp }}/release/"

    # HF_TOKEN is mapped on exactly one step: publish, which re-runs the gate
    token_steps = [s for s in release["steps"] if "HF_TOKEN" in json.dumps(s)]
    assert len(token_steps) == 1
    publish = token_steps[0]
    assert publish["env"] == {"HF_TOKEN": "${{ secrets.HF_TOKEN }}"}
    assert publish["if"] == "inputs.dry_run != true" and "--dry-run" not in publish["run"]
    assert _step_env(publish, INPUTS) == {"HF_TOKEN": "secret-marker"}
    rehearsal = _step(release, "Rehearse the release (dry run)")
    assert rehearsal["if"] == "inputs.dry_run == true" and "--dry-run" in rehearsal["run"]
    for step in (publish, rehearsal):
        for fragment in ('--model "$RELEASE_MODEL"', '--receipt "$RUNNER_TEMP/receipt.json"',
                         '--incumbent-score "$RELEASE_INCUMBENT_SCORE"', '--tag "$RELEASE_TAG"',
                         'fallback=(--paid-fallback-usd "$RELEASE_PAID_FALLBACK_USD")'):
            assert fragment in step["run"]
    assert _step(release, "Install huggingface_hub")["if"] == "inputs.dry_run != true"
    for step in (_step(release, "Write the candidate receipt"), rehearsal):
        assert _step_env(step, INPUTS) == {}
