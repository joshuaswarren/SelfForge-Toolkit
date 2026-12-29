#!/usr/bin/env python3
"""List the call sites in a repo that can open an outbound connection.

    python3 tools/airgap_audit.py                 # counts per mechanism
    python3 tools/airgap_audit.py --sites         # one line per call site
    python3 tools/airgap_audit.py --root ../repo  # another checkout

The scan only finds sites; docs/airgap-audit.md says what happens to each
mechanism in air-gapped mode, and tests/test_airgap_audit.py proves it by
running every mechanism found here under tools/ci_airgap_smoke.py.

Python is resolved through the AST, so aliased and function-local imports count
and docstrings do not. A URL is not a site; the call that would open it is.
A client object is listed once, where it is made; the requests it sends are not.
Tests and CI workflows are left out: they are not local operations. Other
languages are matched by pattern, comment lines removed, so an unusual spelling
can be missed there; the gate blocks it all the same.
"""

import argparse
import ast
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]

# Dotted-name prefix -> mechanism. Longest prefix wins; None means "imports a
# network package but this name opens nothing".
PYTHON_SINKS = {
    "urllib.request": "urllib",
    "urllib.request.Request": None,
    "urllib.request.HTTPRedirectHandler": None,
    "urllib.request.ProxyHandler": None,
    "http.client.HTTPConnection": "http.client",
    "http.client.HTTPSConnection": "http.client",
    "socket.create_connection": "socket",
    "socket.getaddrinfo": "socket",
    "socket.gethostbyname": "socket",
    "socket.socket": "socket",
    "asyncio.open_connection": "socket",
    "ftplib.FTP": "socket",
    "ftplib.FTP_TLS": "socket",
    "imaplib.IMAP4": "socket",
    "imaplib.IMAP4.error": None,
    "imaplib.IMAP4_SSL": "socket",
    "smtplib.SMTP": "socket",
    "smtplib.SMTP_SSL": "socket",
    "zeroconf.Zeroconf": "socket",
    "requests": "requests",
    "httpx": "httpx",
    "httpx.Timeout": None,
    "httpx.Limits": None,
    "httpx.Response": None,
    "httpx.Request": None,
    "httpx.MockTransport": None,
    "httpx.HTTPStatusError": None,
    "httpx2": "httpx",
    "aiohttp.ClientSession": "aiohttp",  # the rest of aiohttp is mostly a server
    "aiohttp.request": "aiohttp",
    "websockets": "websockets",
    "openai": "openai",
    "huggingface_hub": "hf-hub",
    "huggingface_hub.CommitOperationAdd": None,
    "huggingface_hub.CommitOperationCopy": None,
    "datasets.load_dataset": "hf-datasets",
    "fireworks": "vendor-sdk",
    "anthropic": "vendor-sdk",
    "boto3": "vendor-sdk",
    "wandb": "vendor-sdk",
    "vllm.LLM": "hf-from_pretrained",
    "vllm.model_executor.model_loader.get_model": "hf-from_pretrained",
    "mlx_lm.load": "hf-from_pretrained",
    "mlx_lm.utils.load": "hf-from_pretrained",
    "sentence_transformers.SentenceTransformer": "hf-from_pretrained",
    "torch.hub": "vendor-sdk",
    "torch.distributed.init_process_group": "torch-distributed",
}
# Model loaders take a local path or a Hub repo id; only the caller knows which.
LOADER_METHODS = {"from_pretrained", "from_config_pretrained"}
# Named plainly enough to count whatever they are called on: an event loop, or a
# socket module kept in an attribute.
SOCKET_METHODS = {"create_connection", "create_datagram_endpoint", "open_connection"}

NET_PROGRAMS = {
    "aws", "curl", "docker", "gcloud", "gh", "gsutil", "harbor", "hf",
    "huggingface-cli", "llama-server", "mlx_lm.server", "npm", "npx", "pip",
    "pip3", "podman", "rift", "rsync", "scp", "sftp", "ssh", "uv", "uvx",
    "vllm", "wget",
}
NET_GIT = {"clone", "fetch", "ls-remote", "pull", "push", "submodule"}
PACKAGE_MANAGERS = r"apt-get|apt|brew|cargo|dnf|pacman"
PACKAGE_FETCH = r"install|update|upgrade|-S\w*"
# Too common as words to look for in text; counted where Python starts them.
STARTED_PROGRAMS = {"claude", "codex", "omp", "pnpm", "qmd", "tailscale"}
STARTERS = {"Popen", "call", "check_call", "check_output", "create_subprocess_exec", "run"}
SHELL_CMD = re.compile(
    r"(?:^|[;&|(`]|\$\(|\b(?:then|do|else|if|while|until|timeout\s+\S+|sudo|exec)\s)\s*!?\s*"
    r"(?:\w+=\S*\s+)*(?:"
    r"git\s+(?:-C\s+\S+\s+)?(?P<git>" + "|".join(sorted(NET_GIT)) + r")\b"
    r"|\"?(?:[^\s\"]*/)?(?P<prog>" + "|".join(sorted(NET_PROGRAMS, key=len, reverse=True)) + r")\"?\s+[^=\s]"
    # "$RIFT" list, "$HF" upload: a program named by a variable
    r"|\"?\$\{?(?P<var>RIFT|HF)\}?\"?\s+[a-z]"
    r"|(?P<pkg>" + PACKAGE_MANAGERS + r")\s+(?:" + PACKAGE_FETCH + r")(?![\w-])"
    r"|\S*python3?\"?\s+-m\s+(?P<mod>pip|vllm|mlx_lm)\b)",
    re.M,
)
JS_SINK = re.compile(r"\b(fetch|XMLHttpRequest|EventSource|WebSocket|sendBeacon)\s*\(")
# A page we ship or generate that loads something from another host.
REMOTE_ASSET = re.compile(
    r"(?:<(?:script|link|img|iframe)\b[^>]*?(?:src|href)=|@import\s+(?:url\()?)[\"']?https?://([\w.-]+)")


# Programs started from JavaScript or Go: spawn("curl", ...), exec.Command("git", "fetch").
SPAWN_CALL = re.compile(
    r"(?:\b(?:spawn|exec|execFile|launchProcess)(?:Sync|Async)?|\bexec\.Command(?:Context)?)\(\s*(?:ctx,\s*)?"
    r"[\"'`](?:[^\"'`\s]*/)?(?:(?P<prog>" + "|".join(sorted(NET_PROGRAMS, key=len, reverse=True)) + r")(?![\w.-])"
    r"|git\b[^)]{0,120}?\b(?P<git>" + "|".join(sorted(NET_GIT)) + r")\b)")

# Language -> [(mechanism, pattern)]. Group 1 names the call.
NODE_SINKS = [
    ("node-fetch", re.compile(
        r"(?<!function )(?<![\w$.])((?:globalThis\.)?fetch|(?:do|undici)Fetch|\w*[fF]etch(?:Impl|Fn))\s*\("
        r"(?![^()]*\)\s*(?::[^=;]*)?\{)")),
    # The global handed over as a default: `opts.fetchImpl ?? fetch`.
    ("node-fetch", re.compile(r"(?:\?\?|\|\||[^=!<>]=)\s*\(?((?:globalThis\.)?fetch)\b(?!\s*[(\w.:=])")),
    ("node-fetch", re.compile(
        r"\bnew\s+(OpenAI|Anthropic|Honcho|WebSocket|EventSource|StreamableHTTPClientTransport|SSEClientTransport)\s*\(")),
    ("node-http", re.compile(r"(?<![\w$.])(axios(?:\.(?:get|post|put|patch|delete|head|request))?)\s*\(")),
    ("node-http", re.compile(r"\b(https?\.(?:request|get)|https?Request)\s*\(")),
    ("node-socket", re.compile(
        r"\b((?:net|tls)\.(?:connect|createConnection)|dgram\.createSocket|dns\.(?:lookup|resolve\w*))\s*\(")),
]
# In a file that imports one of these: the bare import, or a transport picked by URL scheme.
NODE_HTTP_IMPORT = re.compile(r"[\"'](?:(?:node:)?https?|undici)[\"']")
NODE_REQUEST = ("node-http", re.compile(r"(?<![\w$.])((?:transport\.)?request)\s*\("))
NATIVE_SINKS = {
    ".go": [("native", re.compile(
        r"\b(http\.(?:Get|Post|PostForm|Head|NewRequest\w*)|net\.Dial\w*)\((?!\"unix)"))],
    ".zig": [("native", re.compile(
        r"\b(client\.(?:fetch|request|open|connect)|(?:posix|linux|c)\.(?:connect|sendto))\("))],
    # Qt's connect() wires signals; the socket call always passes an address.
    ".c": [("native", re.compile(
               r"(?<![\w.>])((?:::)?connect(?=\s*\([^;]*addr)|getaddrinfo|curl_easy_perform)\s*\(")),
           ("native", re.compile(r"\b(QNetworkAccessManager|QTcpSocket|QUdpSocket|QWebSocket)\b(?!\s*[>:])")),
           ("native", re.compile(r"(?:\.|->)(connectToHost|(?:get|post|put)(?=\((?:QNetworkRequest|request)\b))\s*\("))],
    ".qml": [("native", re.compile(r"\bnew\s+(XMLHttpRequest)\b")),
             ("native", re.compile(r"^\s*(WebSocket|WebEngineView)\s*\{", re.M)),
             ("browser", re.compile(r"\b(openUrlExternally)\s*\("))],
    # Phone and macOS apps. The gate is Linux only, so these stay outside it.
    ".swift": [("device", re.compile(
        r"\b((?:\w*[sS]ession|shared)\.(?:data|bytes|upload|download|\w+Task)|NWConnection)\s*\("))],
    ".kt": [("device", re.compile(r"(?:\.|\b)(newCall|newWebSocket|openConnection|Socket|loadUrl(?!\(\"about:))\s*\("))],
}
NATIVE_SINKS |= dict.fromkeys((".cc", ".cpp", ".h", ".hpp", ".m", ".mm"), NATIVE_SINKS[".c"])
# JavaScript under one of these is loaded by a page, not by Node.
PAGE_DIRS = {"avatar", "bench-ui", "mobile", "public", "static", "ui", "web"}
TEST_DIRS = {"__tests__", "androidTest", "fixtures", "node_modules", "test", "tests", "Tests"}
TEST_NAME = re.compile(r"^test_|_test\.\w+$|\.(?:test|spec)\.\w+$|^tst_|Tests?\.(?:swift|kt)$")


class Site(NamedTuple):
    path: str
    line: int
    mechanism: str
    call: str


def _sink(name: str) -> str | None:
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        prefix = ".".join(parts[:end])
        if prefix in PYTHON_SINKS:
            return PYTHON_SINKS[prefix]
    return None


class _Python(ast.NodeVisitor):
    def __init__(self, path: str):
        self.path = path
        self.names: dict[str, str] = {}
        self.sites: list[Site] = []

    def add(self, node: ast.AST, mechanism: str, call: str) -> None:
        self.sites.append(Site(self.path, node.lineno, mechanism, call))

    def collect_imports(self, tree: ast.AST) -> None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    self.names[a.asname or a.name.split(".")[0]] = (
                        a.name if a.asname else a.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                for a in node.names:
                    self.names[a.asname or a.name] = f"{node.module}.{a.name}"

    def dotted(self, node: ast.AST) -> str | None:
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name) or node.id not in self.names:
            return None
        return ".".join([self.names[node.id], *reversed(parts)])

    def visit_Call(self, node: ast.Call) -> None:
        name = self.dotted(node.func)
        mechanism = _sink(name) if name else None
        if name == "socket.socket" and node.args and self.dotted(node.args[0]) == "socket.AF_UNIX":
            pass  # another process on this machine
        elif mechanism:
            self.add(node, mechanism, name)
        elif isinstance(node.func, ast.Attribute) and node.func.attr in LOADER_METHODS:
            local = any(
                k.arg == "local_files_only" and isinstance(k.value, ast.Constant) and k.value.value is True
                for k in node.keywords)
            self.add(node, "hf-from_pretrained",
                     ast.unparse(node.func) + (" [local_files_only]" if local else ""))
        elif isinstance(node.func, ast.Attribute) and node.func.attr in SOCKET_METHODS:
            self.add(node, "socket", ast.unparse(node.func))
        self._started(node)
        self.generic_visit(node)

    def _started(self, node: ast.Call) -> None:
        function = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
        if function not in STARTERS or not node.args:
            return
        first = node.args[0]
        if isinstance(first, (ast.List, ast.Tuple)) and first.elts:
            first = first.elts[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            program = first.value.rsplit("/", 1)[-1]
            if program in STARTED_PROGRAMS:
                self.add(node, "spawn", program)

    def _text(self, node: ast.AST, text: str) -> None:
        # Command lines are often built far from where they run, so every string
        # counts. Error and help text that quotes a command is listed as well.
        for m in SHELL_CMD.finditer(text):
            self.add(node, "spawn", "command text: " + _program(m))
        for m in REMOTE_ASSET.finditer(text):
            self.add(node, "browser", "remote asset: " + m[1])

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str):
            self._text(node, node.value)

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        self._text(node, "".join(v.value if isinstance(v, ast.Constant) else "X" for v in node.values))
        for v in node.values:
            if isinstance(v, ast.FormattedValue):
                self.visit(v)

    def visit_Expr(self, node: ast.Expr) -> None:
        if not isinstance(node.value, ast.Constant):  # a bare string is a docstring
            self.generic_visit(node)

    def _argv(self, node: ast.List | ast.Tuple) -> None:
        words = [e.value if isinstance(e, ast.Constant) and isinstance(e.value, str) else None
                 for e in node.elts]
        if len(words) > 1 and words[0]:
            head = words[0].rsplit("/", 1)[-1]
            sub = next((w for w in words[1:] if w in NET_GIT), None)
            # ("curl", "wget", ...) is a list of programs, not a command line.
            if head in NET_PROGRAMS and words[1] not in NET_PROGRAMS:
                self.add(node, "spawn", " ".join(w or "…" for w in words[:3]))
            elif head == "git" and sub:
                self.add(node, "spawn", f"git {sub}")
            elif re.fullmatch(PACKAGE_MANAGERS, head) and re.fullmatch(PACKAGE_FETCH, words[1] or ""):
                self.add(node, "spawn", f"{head} {words[1]}")
        self.generic_visit(node)

    visit_List = visit_Tuple = _argv


def _program(match: re.Match) -> str:
    if match["git"]:
        return f"git {match['git']}"
    if match["mod"]:
        return f"python -m {match['mod']}"
    return match["prog"] or match["pkg"] or match["var"].lower()


def scan_python(path: str, source: str) -> list[Site]:
    tree = ast.parse(source, path)
    visitor = _Python(path)
    visitor.collect_imports(tree)
    visitor.visit(tree)
    return visitor.sites


def scan_shell(path: str, source: str) -> list[Site]:
    sites = []
    for number, line in enumerate(source.splitlines(), 1):
        if not line.lstrip().startswith("#"):
            sites += [Site(path, number, "spawn", _program(m)) for m in SHELL_CMD.finditer(line)]
    return sites


def scan_javascript(path: str, source: str) -> list[Site]:
    sites = []
    for number, line in enumerate(source.splitlines(), 1):
        if not line.lstrip().startswith(("//", "*")):
            sites += [Site(path, number, "browser", m[1]) for m in JS_SINK.finditer(line)]
            sites += [Site(path, number, "browser", "remote asset: " + m[1])
                      for m in REMOTE_ASSET.finditer(line)]
    return sites


def _line(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _match(path: str, source: str, rules: list) -> list[Site]:
    # Blank comment lines rather than dropping them: line numbers must hold.
    text = "\n".join("" if line.lstrip().startswith(("//", "*", "/*")) else line
                     for line in source.splitlines())
    sites = [Site(path, _line(text, m.start(1)), mechanism, m[1])
             for mechanism, rule in rules for m in rule.finditer(text)]
    sites += [Site(path, _line(text, m.start()), "spawn", m["prog"] or f"git {m['git']}")
              for m in SPAWN_CALL.finditer(text)]
    # HTML that a program writes out is opened in a browser later.
    return sites + [Site(path, _line(text, m.start()), "browser", "remote asset: " + m[1])
                    for m in REMOTE_ASSET.finditer(text)]


def scan_node(path: str, source: str) -> list[Site]:
    if PAGE_DIRS & set(Path(path).parts):
        return scan_javascript(path, source)
    return _match(path, source, NODE_SINKS + [NODE_REQUEST] * bool(NODE_HTTP_IMPORT.search(source)))


def scan_native(path: str, source: str) -> list[Site]:
    return _match(path, source, NATIVE_SINKS[Path(path).suffix])


SCANNERS = {".py": scan_python, ".sh": scan_shell}
SCANNERS |= dict.fromkeys((".html", ".css", ".tsx", ".jsx"), scan_javascript)
SCANNERS |= dict.fromkeys((".js", ".mjs", ".cjs", ".ts", ".mts", ".cts"), scan_node)
SCANNERS |= dict.fromkeys(NATIVE_SINKS, scan_native)


def is_test(path: Path) -> bool:
    return bool(TEST_DIRS & set(path.parts[:-1]) or TEST_NAME.search(path.name))


def scan(root: Path = ROOT) -> list[Site]:
    files = subprocess.run(["git", "ls-files", "-z"], cwd=root, check=True,
                           capture_output=True, text=True).stdout.split("\0")
    sites = []
    for name in files:
        path = Path(name)
        if path.suffix in SCANNERS and not is_test(path) and (root / path).is_file():
            sites += SCANNERS[path.suffix](name, (root / path).read_text(encoding="utf-8", errors="replace"))
    return sorted(set(sites))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sites", action="store_true", help="print every site, not just counts")
    parser.add_argument("--root", type=Path, default=ROOT, help="checkout to scan (default: this one)")
    args = parser.parse_args()
    sites = scan(args.root)
    if args.sites:
        for s in sites:
            print(f"{s.path}:{s.line}\t{s.mechanism}\t{s.call}")
    for mechanism, count in sorted(Counter(s.mechanism for s in sites).items()):
        files = len({s.path for s in sites if s.mechanism == mechanism})
        print(f"{mechanism:20} {count:4} sites in {files:3} files", file=sys.stderr)
    print(f"{'total':20} {len(sites):4} sites in {len({s.path for s in sites}):3} files", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
