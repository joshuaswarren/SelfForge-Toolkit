"""Extract a Python candidate from an OptBench model reply without executing it."""
from __future__ import annotations

import ast
import re


def _source_block(source: str) -> tuple[str, bool]:
    source = re.sub(r"<\|[^|]*\|>", "", source)
    lines = [line for line in source.splitlines()
             if not line.lstrip().startswith(("import ", "from "))]
    while lines:
        try:
            body = ast.parse("\n".join(lines)).body
            break
        except SyntaxError:
            lines.pop()
    else:
        return "", False
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    ends = [node.end_lineno or node.lineno for node in body
            if isinstance(node, (*functions, ast.ClassDef, ast.Assign, ast.AnnAssign))]
    forward = any(isinstance(node, functions) and node.name == "forward" for node in body)
    return "\n".join(lines[:max(ends)] if ends else lines), forward


def extract_candidate_source(reply: str) -> str:
    """Prefer the last fenced block defining forward, not a trailing example."""
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", reply, re.S)
    if not blocks:
        bare = reply[reply.index("def forward"):] if "def forward" in reply else reply
        return _source_block(bare)[0]
    fallback = None
    for block in reversed(blocks):
        source, has_forward = _source_block(block)
        if has_forward:
            return source
        if fallback is None:
            fallback = source
    return fallback or ""
