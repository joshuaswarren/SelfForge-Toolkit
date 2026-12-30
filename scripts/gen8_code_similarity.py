"""Static code comparisons for trace hygiene. Never import or execute traced code."""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import re
import tokenize
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from functools import lru_cache
from textwrap import dedent

FENCE = re.compile(r"```[\w+.-]*[ \t]*\n(.*?)```", re.S)
_FUNCTION = re.compile(r"^[ \t]*(?:async[ \t]+)?def[ \t]+\w+[ \t]*\(", re.M)
_SHADER = re.compile(r"#\s*(?:version\s+\d+|include\s*<metal_stdlib>)|\b(?:kernel\s+void|void\s+main)\b")
_TOKENS = re.compile(r"\w+|[^\s\w]")
_SHINGLE = 5
_MIN_SIMILARITY = 0.85


def _bindings(tree: ast.AST) -> dict[str, str]:
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if len(node.body) > 1 and ast.get_docstring(node, clean=False) is not None:
                del node.body[0]
            node.name = names.setdefault(node.name, f"v{len(names)}")
        elif isinstance(node, ast.alias) and node.asname:
            names[node.asname] = node.name
            node.asname = None
        elif isinstance(node, ast.arg):
            node.arg = names.setdefault(node.arg, f"v{len(names)}")
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.setdefault(node.id, f"v{len(names)}")
    return names


def _python(tree: ast.AST) -> str:
    """Number bindings in tree order. Preserve literals, operators and external APIs."""
    names = _bindings(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            node.id = names.get(node.id, node.id)
    return ast.unparse(tree)


@lru_cache(maxsize=256)
def _canonical(source: str) -> tuple[str, ...]:
    if "def" in source and _FUNCTION.search(source):
        try:
            tree = ast.parse(dedent(source).strip())
            whole = _python(tree)
            if len(tree.body) == 1 and isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
                return (whole,)
            functions = (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
            return (whole, *(_python(n) for n in functions))
        except (SyntaxError, ValueError, RecursionError):
            return ()
    if _SHADER.search(source):
        bare = re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.S)
        return (" ".join(_TOKENS.findall(bare)),)
    return ()


def normalized(text: str) -> str:
    """Canonicalize complete code blocks without discarding the rest of a training example."""
    if "```" in text:
        return FENCE.sub(lambda m: (_canonical(m[1]) or (m[0],))[0], text)
    return (_canonical(text) or (text,))[0]


def documents(text: str) -> Iterator[str]:
    """Include the source inside Apple JSON replies, raw tool arguments and Markdown."""
    yield text
    if "```" in text:
        for i, part in enumerate(text.split("```")):
            if i % 2:
                part = re.sub(r"^[\w+.-]*[ \t]*\r?\n", "", part)
            if part.strip():
                yield from documents(part)
    if text.lstrip().startswith(("{", "[")):
        try:
            value = json.loads(text)
        except ValueError:
            return
        yield from strings(value)


def strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield from documents(value)
    elif isinstance(value, dict):
        for key, part in value.items():
            if "-" in key:
                yield key
            yield from strings(part)
    elif isinstance(value, list):
        for part in value:
            yield from strings(part)


@lru_cache(maxsize=128)
def _grams(source: str) -> set[tuple[str, ...]]:
    tokens = _TOKENS.findall(source)
    return {tuple(tokens[i:i + _SHINGLE]) for i in range(len(tokens) - _SHINGLE + 1)}


class CodeIndex:
    """Inverted index: count shared shingles once per distinct reference, not per task or pair."""

    def __init__(self, docs: Iterable[str]):
        self.sizes: dict[str, int] = {}
        self.postings: dict[tuple[str, ...], list[str]] = defaultdict(list)
        for text in dict.fromkeys(docs):
            for doc in documents(text):
                for source in _canonical(doc):
                    key = hashlib.sha256(source.encode()).hexdigest()
                    if key not in self.sizes:
                        grams = _grams(source)
                        self.sizes[key] = len(grams)
                        for gram in grams:
                            self.postings[gram].append(key)

    def match(self, sources: Iterable[str]) -> dict | None:
        best = None
        for source in sources:
            key = hashlib.sha256(source.encode()).hexdigest()
            if key in self.sizes:
                return {"reference_sha256": key, "similarity": 1.0}
            grams = _grams(source)
            common = Counter(k for g in grams for k in self.postings.get(g, ()))
            for k, count in common.items():
                score = count / (len(grams) + self.sizes[k] - count)
                if score >= _MIN_SIMILARITY and (best is None or (score, k) > best):
                    best = score, k
        if best is not None:
            return {"reference_sha256": best[1], "similarity": best[0]}
        return None


def sources(docs: Iterable[str]) -> tuple[str, ...]:
    """A trace may paste an unfenced function between two paragraphs."""
    found: dict[str, None] = {}
    for doc in docs:
        canonical = _canonical(doc)
        if canonical:
            found.update(dict.fromkeys(canonical))
        elif "def" in doc and "```" not in doc:
            for start in _FUNCTION.finditer(doc):
                try:
                    block = inspect.getblock(doc[start.start():].splitlines(keepends=True))
                except (SyntaxError, tokenize.TokenError):
                    continue
                found.update(dict.fromkeys(_canonical("".join(block))))
    return tuple(found)
