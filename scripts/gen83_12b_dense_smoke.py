#!/usr/bin/env python3
"""Generate on a Mac Studio from one freshly built Gen-8.3 quant."""

import argparse
import json
import platform
import re
import signal
import socket
import subprocess
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PROMPT = "Name three common colors in a short sentence."
MAX_TOKENS = 32


def studio_model() -> str:
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise RuntimeError("smoke test requires native Apple silicon macOS")
    model = subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip()
    # Known Mac Studio model identifiers (M1 through M3/M4).
    if model not in {"Mac13,1", "Mac13,2", "Mac14,13", "Mac14,14", "Mac15,14", "Mac16,9"}:
        raise RuntimeError(f"unsupported Mac Studio hardware identifier: {model}")
    return model


def run_mlx(path: Path) -> tuple[str, int]:
    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    mx.set_default_device(mx.gpu)
    config = json.loads((path / "config.json").read_text())
    quant = config["quantization"]
    if (quant["bits"], quant["group_size"]) != (4, 64):
        raise ValueError("expected MLX 4-bit group-64 weights")
    model, processor = load(str(path), strict=True)
    prompt = apply_chat_template(processor, config, PROMPT, enable_thinking=False)
    result = generate(
        model, processor, prompt, max_tokens=MAX_TOKENS, temperature=0.0,
        skip_special_tokens=True, verbose=False,
    )
    return result.text, result.generation_tokens


def run_gguf(path: Path, server: Path, log: Path) -> tuple[str, int]:
    import gguf

    reader = gguf.GGUFReader(path)
    file_type = reader.get_field("general.file_type")
    if file_type is None or file_type.contents() != gguf.LlamaFileType.MOSTLY_Q4_K_M:
        raise ValueError("expected a Q4_K_M GGUF")
    del reader
    with socket.socket() as endpoint:
        endpoint.bind(("127.0.0.1", 0))
        port = endpoint.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    command = [
        str(server), "--model", str(path), "--host", "127.0.0.1", "--port", str(port),
        "--device", "MTL0", "--gpu-layers", "all", "--verbosity", "4", "--offline",
        "--ctx-size", "1024", "--parallel", "1", "--reasoning", "off", "--threads", "4",
    ]
    with log.open("wb") as output, subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
    ) as process:
        try:
            deadline = time.monotonic() + 120
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    with urlopen(base + "/health", timeout=2) as response:
                        if json.load(response)["status"] == "ok":
                            break
                except HTTPError as exc:
                    if exc.code != 503:
                        raise
                except (URLError, TimeoutError):
                    pass
                time.sleep(0.5)
            else:
                raise RuntimeError(f"llama-server did not become ready (exit={process.poll()})")
            data = json.dumps({
                "messages": [{"role": "user", "content": PROMPT}], "stream": False,
                "max_tokens": MAX_TOKENS, "temperature": 0, "seed": 42,
            }).encode()
            request = Request(
                base + "/v1/chat/completions", data=data, headers={"Content-Type": "application/json"},
            )
            with urlopen(request, timeout=120) as response:
                result = json.load(response)
            if process.poll() is not None:
                raise RuntimeError(f"llama-server crashed after generation (exit={process.returncode})")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    raise
    if process.returncode not in (0, -signal.SIGTERM):
        raise RuntimeError(f"llama-server quit abnormally (exit={process.returncode})")
    server_log = log.read_text(errors="replace")
    if not re.search(r"offloaded [1-9]\d*/\d+ layers to GPU", server_log):
        raise RuntimeError("llama-server did not report Metal offload")
    return result["choices"][0]["message"]["content"], result["usage"]["completion_tokens"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("mlx", "gguf"))
    parser.add_argument("model", type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--llama-server", type=Path, default=Path("/opt/homebrew/bin/llama-server"))
    args = parser.parse_args()
    machine = studio_model()
    start = time.monotonic()
    if args.backend == "mlx":
        text, tokens = run_mlx(args.model.resolve())
    else:
        log = args.receipt.with_suffix(".server.log")
        text, tokens = run_gguf(args.model.resolve(), args.llama_server, log)
    if not isinstance(text, str) or not text.strip() or not 0 < tokens <= MAX_TOKENS:
        raise RuntimeError(f"{args.backend}: no non-empty completion within token budget")
    evidence = {
        "backend": args.backend, "device": "Metal", "machine": machine,
        "macos": platform.mac_ver()[0], "arch": platform.machine(), "prompt": PROMPT,
        "completion": text, "completion_tokens": tokens, "crashes": 0,
        "seconds": round(time.monotonic() - start, 3),
    }
    args.receipt.write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence))


if __name__ == "__main__":
    main()
