"""TwinEnv OS-level domain randomization presets E1-E5 (#238)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import fineenvs as fe  # noqa: E402


def test_five_presets_have_valid_shape():
    assert sorted(fe.TWINENV_PRESETS) == ["E1", "E2", "E3", "E4", "E5"]
    names = set()
    for pid, p in fe.TWINENV_PRESETS.items():
        assert p["name"] and isinstance(p["env"], dict)
        assert isinstance(p["attrs"], dict)
        for k, v in p["env"].items():
            assert isinstance(k, str) and (v is None or isinstance(v, str))
        names.add(p["name"])
    assert len(names) == 5
    # E1 is the untouched control group
    assert fe.TWINENV_PRESETS["E1"]["env"] == {}


def test_twinenv_env_resolves_sets_and_unsets():
    base = {"PATH": "/a:/b", "LC_ALL": "en_US.UTF-8", "EDITOR": "vim",
            "HOME": "/home/u"}
    env = fe.twinenv_env("E2", base=base)
    assert env["LC_ALL"] == "C" and env["TERM"] == "dumb"
    assert env["PATH"] == "/usr/bin:/bin"
    assert "EDITOR" not in env  # preset unsets it
    assert env["HOME"] == "/home/u"  # untouched keys survive
    # E1 = pure baseline
    assert fe.twinenv_env("E1", base=base) == base


def test_preset_validation_and_copy():
    p = fe.twinenv_preset("E4")
    assert p["attrs"]["umask"] == "027"
    p["env"]["INJECTED"] = "x"  # mutation must not leak into the registry
    assert "INJECTED" not in fe.TWINENV_PRESETS["E4"]["env"]
    with pytest.raises(ValueError, match="unknown TwinEnv preset"):
        fe.twinenv_preset("E9")


def test_assign_twinenv_is_deterministic_and_covers_presets():
    seen = {fe.assign_twinenv(f"task/{i}") for i in range(200)}
    assert fe.assign_twinenv("task/7") == fe.assign_twinenv("task/7")
    assert len(seen) >= 3  # varied across tasks
    subset = fe.assign_twinenv("task/7", presets=["E2", "E5"])
    assert subset in ("E2", "E5")
    with pytest.raises(ValueError, match="nonempty subset"):
        fe.assign_twinenv("task/7", presets=["E9"])
    with pytest.raises(ValueError, match="nonempty subset"):
        fe.assign_twinenv("task/7", presets=[])


def test_apply_twinenv_stamps_verifier_without_mutating():
    task = {"task_id": "x/1", "verifier": {"kind": "harbor", "answer": "a"}}
    rec = fe.apply_twinenv(task, "E3")
    assert rec["verifier"]["twinenv"] == "E3"
    assert rec["verifier"]["env_delta"]["TZ"] == "America/New_York"
    assert rec["verifier"]["kind"] == "harbor"  # existing fields preserved
    assert "twinenv" not in task["verifier"]  # input untouched
    e4 = fe.apply_twinenv(task, "E4")
    assert e4["verifier"]["twinenv_attrs"] == {"umask": "027"}
    e1 = fe.apply_twinenv(task, "E1")
    assert "twinenv_attrs" not in e1["verifier"]  # no attrs -> no key
