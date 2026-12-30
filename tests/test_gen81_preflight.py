"""Gen-8.1 preflight validator: the three standing rules, refused before a GPU is allocated."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import gen81_preflight as pf  # noqa: E402  # pyright: ignore[reportMissingImports]

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def _config(**over):
    cfg = {"dense": {"lr": 3.0e-5},
           "post_step": {"kind": "fisher_catalyzed", "lambda": 0.25, "rho": 0.2,
                         "fisher_on": "retained"}}
    cfg.update(over)
    return cfg


def _post_step(**over):
    post = dict(_config()["post_step"])
    post.update(over)
    return post


def _rows(tmp_path, n, name="curated.jsonl"):
    path = tmp_path / name
    path.write_text("".join(f'{{"id": {i}, "prompt": "p{i}"}}\n' for i in range(n)),
                    encoding="utf-8")
    return path


# ---- curated rows -------------------------------------------------------------------------

def test_a_run_at_every_limit_passes():
    assert pf.validate(_config(), 1200) == []


def test_one_row_short_is_refused():
    problems = pf.validate(_config(), 1199)
    assert len(problems) == 1
    assert "1199" in problems[0] and "1200" in problems[0]


def test_blank_lines_are_not_rows(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"id": 0}\n\n   \n{"id": 1}\n\n', encoding="utf-8")
    assert pf.count_curated_rows(path) == 2


@pytest.mark.parametrize("text, reason", [
    ('{"id": 0}\nnot json\n', "2"),
    ('{"id": 0}\n[1, 2]\n', "2"),
    ('{"id": 0}\n"a string"\n', "2"),
])
def test_a_line_that_is_not_a_json_object_is_bad_input(tmp_path, text, reason):
    path = tmp_path / "rows.jsonl"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(pf.BadInput, match=reason):
        pf.count_curated_rows(path)


def test_a_missing_rows_file_is_bad_input(tmp_path):
    with pytest.raises(pf.BadInput):
        pf.count_curated_rows(tmp_path / "absent.jsonl")


def test_an_empty_rows_file_counts_zero(tmp_path):
    assert pf.count_curated_rows(_rows(tmp_path, 0)) == 0


# ---- dense learning rate ------------------------------------------------------------------

@pytest.mark.parametrize("lr", [3.0e-5, 2.9e-5, 1e-6])
def test_dense_lr_at_or_under_the_cap_passes(lr):
    assert pf.validate(_config(dense={"lr": lr}), 1200) == []


def test_dense_lr_above_the_cap_is_refused():
    problems = pf.validate(_config(dense={"lr": 3.01e-5}), 1200)
    assert problems == ["dense.lr: 3.01e-05 is above the cap of 3e-05"]


def test_dense_lr_cap_is_the_limit_itself_and_not_one_float_more():
    assert pf.DENSE_LR_CAP == 3e-5
    over = math.nextafter(pf.DENSE_LR_CAP, 1.0)
    assert pf.validate(_config(dense={"lr": over}), 1200) == [
        f"dense.lr: {over!r} is above the cap of 3e-05"]


@pytest.mark.parametrize("value", [0, -1e-5, float("nan"), float("inf"), float("-inf"),
                                   True, False, None, [3e-5]])
def test_dense_lr_must_be_a_positive_finite_number(value):
    problems = pf.validate(_config(dense={"lr": value}), 1200)
    assert len(problems) == 1
    assert problems[0].startswith("dense.lr:") and "positive" in problems[0]


def test_dense_lr_written_as_text_is_refused_and_names_the_fix():
    problems = pf.validate(_config(dense={"lr": "3e-5"}), 1200)
    assert len(problems) == 1
    assert "string" in problems[0] and "3.0e-5" in problems[0]


@pytest.mark.parametrize("dense", [None, 3, "dense", {"learning_rate": 1e-5}])
def test_a_dense_section_without_an_lr_is_refused(dense):
    config = _config()
    if dense is None:
        del config["dense"]
    else:
        config["dense"] = dense
    problems = pf.validate(config, 1200)
    assert len(problems) == 1
    assert problems[0].startswith("dense")


# ---- Fisher-catalyzed post_step -----------------------------------------------------------

def test_post_step_at_every_limit_passes():
    post = _post_step(**{"lambda": 1, "rho": 1, "fisher_on": "new"})
    assert pf.validate(_config(post_step=post), 1200) == []


@pytest.mark.parametrize("kind", ["graft", "Fisher_Catalyzed", None])
def test_post_step_must_be_fisher_catalyzed(kind):
    problems = pf.validate(_config(post_step=_post_step(kind=kind)), 1200)
    assert problems == [f"post_step.kind: {kind!r}, must be fisher_catalyzed"]


@pytest.mark.parametrize("key", ["lambda", "rho"])
@pytest.mark.parametrize("value", [0, -0.25, 1.01, float("nan"), float("inf"), True, "0.25"])
def test_post_step_lambda_and_rho_are_above_zero_and_at_most_one(key, value):
    problems = pf.validate(_config(post_step=_post_step(**{key: value})), 1200)
    assert len(problems) == 1
    assert problems[0].startswith(f"post_step.{key}:")


@pytest.mark.parametrize("key", ["lambda", "rho"])
def test_post_step_lambda_and_rho_allow_one_and_refuse_one_float_more(key):
    over = math.nextafter(1.0, 2.0)
    assert pf.validate(_config(post_step=_post_step(**{key: over})), 1200) == [
        f"post_step.{key}: {over!r} is above 1"]


def test_post_step_fisher_on_is_retained_or_new():
    problems = pf.validate(_config(post_step=_post_step(fisher_on="both")), 1200)
    assert problems == ["post_step.fisher_on: 'both', must be one of ('retained', 'new')"]


@pytest.mark.parametrize("key", ["kind", "lambda", "rho", "fisher_on"])
def test_post_step_with_a_missing_key_is_refused(key):
    post = _post_step()
    del post[key]
    problems = pf.validate(_config(post_step=post), 1200)
    assert problems == [f"post_step.{key}: missing"]


@pytest.mark.parametrize("post_step", [None, ["fisher_catalyzed"], "fisher_catalyzed"])
def test_a_run_without_a_post_step_mapping_is_refused(post_step):
    config = _config()
    if post_step is None:
        del config["post_step"]
    else:
        config["post_step"] = post_step
    problems = pf.validate(config, 1200)
    assert len(problems) == 1
    assert problems[0].startswith("post_step:")


# ---- all rules together -------------------------------------------------------------------

def test_every_broken_rule_is_reported_not_only_the_first():
    config = _config(dense={"lr": 1e-3}, post_step=_post_step(kind="graft", rho=2))
    problems = pf.validate(config, 10)
    assert [p.split(":")[0] for p in problems] == [
        "curated rows", "dense.lr", "post_step.kind", "post_step.rho"]


# ---- command line -------------------------------------------------------------------------

def test_cli_exits_zero_for_a_run_that_may_start(tmp_path, capsys):
    config = tmp_path / "gen81.yaml"
    config.write_text("dense:\n  lr: 3.0e-5\npost_step:\n  kind: fisher_catalyzed\n"
                      "  lambda: 0.25\n  rho: 0.2\n  fisher_on: retained\n",
                      encoding="utf-8")
    rc = pf.main(["--config", str(config), "--curated", str(_rows(tmp_path, 1200))])
    out = capsys.readouterr().out
    assert rc == 0
    assert out.startswith("PASS") and "1200" in out


def test_cli_exits_one_and_lists_each_broken_rule(tmp_path, capsys):
    config = tmp_path / "gen81.yaml"
    config.write_text("dense:\n  lr: 1e-3\npost_step:\n  kind: graft\n"
                      "  lambda: 0.25\n  rho: 0.2\n  fisher_on: retained\n",
                      encoding="utf-8")
    rc = pf.main(["--config", str(config), "--curated", str(_rows(tmp_path, 5))])
    out = capsys.readouterr().out
    assert rc == 1
    assert out.count("REFUSED") == 3
    assert "dense.lr" in out and "post_step.kind" in out and "5" in out
    assert "PASS" not in out


def test_cli_refuses_the_rate_pyyaml_reads_as_text(tmp_path, capsys):
    config = tmp_path / "gen81.yaml"
    config.write_text("dense:\n  lr: 3e-5\npost_step:\n  kind: fisher_catalyzed\n"
                      "  lambda: 0.25\n  rho: 0.2\n  fisher_on: retained\n",
                      encoding="utf-8")
    rc = pf.main(["--config", str(config), "--curated", str(_rows(tmp_path, 1200))])
    out = capsys.readouterr().out
    assert rc == 1
    assert "string" in out and "3.0e-5" in out


@pytest.mark.parametrize("config_text", ["just a string\n", "- a\n- b\n", "dense: [\n"])
def test_cli_exits_two_for_a_config_that_cannot_be_read(tmp_path, capsys, config_text):
    config = tmp_path / "gen81.yaml"
    config.write_text(config_text, encoding="utf-8")
    rc = pf.main(["--config", str(config), "--curated", str(_rows(tmp_path, 1200))])
    assert rc == 2
    assert "BAD INPUT" in capsys.readouterr().err


def test_cli_exits_two_for_a_missing_config_and_for_a_broken_rows_file(tmp_path, capsys):
    good = tmp_path / "good.yaml"
    good.write_text("dense:\n  lr: 3.0e-5\npost_step:\n  kind: fisher_catalyzed\n"
                    "  lambda: 0.25\n  rho: 0.2\n  fisher_on: retained\n",
                    encoding="utf-8")
    rows = _rows(tmp_path, 1200)
    assert pf.main(["--config", str(tmp_path / "absent.yaml"), "--curated", str(rows)]) == 2
    rows.write_text('{"id": 0}\nbroken\n', encoding="utf-8")
    assert pf.main(["--config", str(good), "--curated", str(rows)]) == 2
    assert capsys.readouterr().err.count("BAD INPUT") == 2


# ---- what the validator must not do, and the one it mirrors -------------------------------

def test_validation_imports_no_gpu_library():
    code = ("import sys; import gen81_preflight as pf; "
            f"assert pf.validate({_config()!r}, 1200) == []; "
            "assert 'torch' not in sys.modules, sorted(m for m in sys.modules if 'torch' in m)")
    done = subprocess.run([sys.executable, "-c", code], cwd=SCRIPTS, capture_output=True,
                          text=True, check=False)
    assert done.returncode == 0, done.stderr


def test_post_step_bounds_match_catalyst_merge():
    import torch

    import catalyst_merge as cm

    assert pf.FISHER_ON == cm.FISHER_ON
    fisher = torch.ones(2, 2)
    assert cm.fisher_mask(fisher, 1.0).sum() == 4  # rho 1 is the whole tensor
    for rho in (0.0, 1.01):
        with pytest.raises(cm.Refused):
            cm.fisher_mask(fisher, rho)
    for fisher_on in pf.FISHER_ON:
        cm.fisher_mask(fisher, 0.5, fisher_on)
    with pytest.raises(cm.Refused):
        cm.fisher_mask(fisher, 0.5, "both")
    assert cm._check_lambdas([1.0]) == [1.0]
    for lambdas in ([0.0], [1.01]):
        with pytest.raises(cm.Refused):
            cm._check_lambdas(lambdas)
