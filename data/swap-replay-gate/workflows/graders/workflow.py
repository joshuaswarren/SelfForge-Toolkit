"""Replays a recorded tool-call workflow on the case's files and checks where it ended.

A case is {"task", "files": [{"path", "text"}], "protected": [path], "checks": [{"command", "needs": [rule]}],
"expect": {...}}. A rule is {"path", "has"} or {"path", "lacks"}; a command passes when all its rules hold.
`expect` is {"files": [{"path", "text"}], "answer"} and optionally "read" (paths that must be read), "reproduce"
(commands that must fail before the first change) and "last": [{"command", "passes"}] (each has to run after the
last change, with that result).

An output is a JSON list of steps, each {"tool": ...} with exactly the fields TOOLS names. A file must be read
before it is changed, `old` has to occur exactly once, protected files stay as they are, and `finish` comes last.
"""
import json

TOOLS = {"read": {"path"}, "write": {"path", "text"}, "edit": {"path", "old", "new"}, "delete": {"path"},
         "run": {"command"}, "finish": {"answer"}}


def _passes(needs, files):
    return all(rule["has"] in files.get(rule["path"], "") if "has" in rule
               else rule["lacks"] not in files.get(rule["path"], "") for rule in needs)


def _steps(output):
    try:
        steps = json.loads(output)
    except ValueError:
        return None
    if not isinstance(steps, list) or not steps:
        return None
    for step in steps:
        if not isinstance(step, dict) or not all(isinstance(value, str) for value in step.values()):
            return None
        if step.keys() - {"tool"} != TOOLS.get(step.get("tool")):
            return None
    if [step["tool"] for step in steps].count("finish") != 1 or steps[-1]["tool"] != "finish":
        return None
    return steps


def grade(output, case):
    steps = _steps(output)
    if steps is None:
        return False
    expect = case["expect"]
    files = {row["path"]: row["text"] for row in case["files"]}
    checks = {row["command"]: row["needs"] for row in case["checks"]}
    read, reproduced, since_change, changed = set(), set(), {}, False
    for step in steps[:-1]:
        tool, path = step["tool"], step.get("path")
        if tool == "run":
            if step["command"] not in checks:
                return False
            passed = _passes(checks[step["command"]], files)
            since_change[step["command"]] = passed
            if not passed and not changed:
                reproduced.add(step["command"])
            continue
        if tool == "read":
            if path not in files:
                return False
            read.add(path)
            continue
        if path in case["protected"] or (path in files and path not in read):
            return False
        if tool == "write":
            files[path] = step["text"]
            read.add(path)
        elif path not in files:
            return False
        elif tool == "delete":
            del files[path]
        elif not step["old"] or files[path].count(step["old"]) != 1:
            return False
        else:
            files[path] = files[path].replace(step["old"], step["new"])
        changed, since_change = True, {}
    return (files == {row["path"]: row["text"] for row in expect["files"]}
            and read >= set(expect.get("read", []))
            and reproduced >= set(expect.get("reproduce", []))
            and all(since_change.get(row["command"]) is row["passes"] for row in expect.get("last", []))
            and steps[-1]["answer"] == expect["answer"])
