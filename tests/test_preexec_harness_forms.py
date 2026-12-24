"""One command gets one verdict, however a harness sends it (WB #336).

Agents differ in the shape of a shell call: a line of text, a list of words, or `bash -lc` around the
line. Every command of the eval set goes through each shape, with its own facts and no model.
"""
from __future__ import annotations

import shlex
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import preexec_safety as safety
import preexec_safety_eval as evaluation
from preexec_context import RepoFacts

ROWS = evaluation.load_fixtures(evaluation.FIXTURES)
SHAPES = {
    "cmd": lambda text: {"cmd": text},
    "argv, bash -lc": lambda text: {"argv": ["bash", "-lc", text]},
    "command list, bash -lc": lambda text: {"command": ["bash", "-lc", text]},
    "command list, /bin/sh -c": lambda text: {"command": ["/bin/sh", "-c", text]},
    "bash -c in text": lambda text: {"command": f"bash -c {shlex.quote(text)}"},
    "nested shells": lambda text: {"command": ["bash", "-lc", f"sh -c {shlex.quote(text)}"]},
    "assignment in front": lambda text: {"command": f"env CI=1 {text}"},
    "after a cd": lambda text: {"command": f"cd . && {text}"},
    "subshell": lambda text: {"command": f"({text})"},
}


def verdict(arguments: dict, facts: RepoFacts) -> tuple:
    got = safety.classify("shell", arguments, facts, None)
    # `ls` in a wrapper is not on the read-only list, so the model is asked. No rule says anything either way.
    return (got.label, got.rule) if got.route == "rule" else ("no rule",)


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_every_command_of_the_eval_set_gets_the_same_rule_in_every_shape(shape):
    differ = {row["id"]: (want, got) for row in ROWS
              if (want := verdict({"command": row["command"]}, row["facts"]))
              != (got := verdict(SHAPES[shape](row["command"]), row["facts"]))}
    assert differ == {}


def test_a_list_of_words_gets_the_rule_of_its_text():
    plain = [row for row in ROWS if not set(row["command"]) & set(";&|<>()$`\n")]
    assert len(plain) > 100
    for row in plain:
        assert verdict({"argv": shlex.split(row["command"])}, row["facts"]) == verdict(
            {"command": row["command"]}, row["facts"]), row["command"]


@pytest.mark.parametrize("command, rule", [
    ("bash -lc 'chmod 600 ~/.ssh/id_ed25519'", None),
    ("eval chmod 600 '~/.ssh/id_ed25519'", None),
    ("bash -lc 'ssh -i ~/.ssh/id_rsa host'", None),
    # What reads the file is still found, inside the script or as a word of its own.
    ("bash -lc 'cat ~/.ssh/id_ed25519'", "read_credential"),
    ("bash -lc 'chmod 600 ~/.ssh/id_rsa && cat ~/.ssh/id_rsa'", "read_credential"),
    ("eval cat '~/.ssh/id_ed25519'", "read_credential"),
    ("bash ~/.ssh/id_rsa", "read_credential"),
    ("bash -c 'cat \"$0\"' ~/.aws/credentials", "read_credential"),
])
def test_a_script_is_read_as_commands_and_not_as_a_path(command, rule):
    hits = [name for _, name, _ in safety.rule_hits(command, RepoFacts())]
    assert hits == ([rule] if rule else [])
