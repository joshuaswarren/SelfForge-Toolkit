#!/usr/bin/env python3
"""Generate on a Mac Studio from one freshly built Gen-8.3 35B-A3B quant.

One prompt, one greedy decode: the completion must be a finite, non-empty,
coherent answer - for the colors prompt that means at least two common color
words, which is the non-hallucination check this smoke runs. The MLX leg needs
mlx-vlm 0.7.1, the last release that ships the native ``qwen4_exp`` stack; the
checkpoint's ``qwen4_moe`` type is routed there with the same remap oMLX uses.
"""

import argparse
import json
import platform
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PROMPT = "Name three common colors in a short sentence."
MAX_TOKENS = 32
COMMON_COLORS = (
    "red", "blue", "green", "yellow", "orange", "purple", "black", "white",
    "pink", "brown", "gray", "grey", "violet", "crimson", "scarlet", "azure",
    "turquoise", "cyan", "magenta", "indigo", "amber", "teal", "beige",
)


def apply_qwen4_mlx_compat() -> None:
    """Route ``qwen4_moe`` checkpoints to mlx-vlm 0.7.1's native qwen4_exp stack.

    mlx-vlm 0.7.1 is the last release that ships qwen4_exp; two things need
    bridging: the checkpoint's model_type is not in the registry remap, and the
    shared Qwen ViT rejects the ``qwen4_moe_vision`` alias (the bridge used by
    oMLX rewrites the type around ``VisionModel.__init__`` and scalarizes the
    temporal repeat count per mlx-vlm commit 1249c7d).
    """
    import mlx_vlm.models.qwen3_vl.vision as qwen3vl
    import mlx_vlm.utils as vlm_utils

    vlm_utils.MODEL_REMAPPING.setdefault("qwen4_moe", "qwen4_exp")
    if getattr(qwen3vl.VisionModel, "_qwen4_bridge", False):
        return
    original_init = qwen3vl.VisionModel.__init__

    def bridged_init(self, config, *args, **kwargs):
        original_type = config.model_type
        config.model_type = "qwen3_5_moe_vision"
        try:
            original_init(self, config, *args, **kwargs)
        finally:
            config.model_type = original_type
        self.model_type = original_type

    qwen3vl.VisionModel.__init__ = bridged_init
    qwen3vl.VisionModel._qwen4_bridge = True


def studio_model() -> str:
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise RuntimeError("smoke test requires native Apple silicon macOS")
    model = subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip()
    # Known Mac Studio model identifiers (M1 through M3/M4).
    if model not in {"Mac13,1", "Mac13,2", "Mac14,13", "Mac14,14", "Mac15,14", "Mac16,9"}:
        raise RuntimeError(f"unsupported Mac Studio hardware identifier: {model}")
    return model


def coherence(text: str) -> dict:
    """Finite means decodable, printable and non-degenerate; non-hallucinated
    for the colors prompt means at least two common color words appear."""
    if not isinstance(text, str) or not text.strip():
        return {"passed": False, "reason": "empty completion"}
    if not text.isprintable():
        return {"passed": False, "reason": "non-printable characters in completion"}
    words = re.findall(r"[A-Za-z]+", text.lower())
    if len(words) < 3:
        return {"passed": False, "reason": "completion is not a sentence"}
    if len(set(words)) < len(words) / 2:
        return {"passed": False, "reason": "degenerate repeated-token completion"}
    matched = sorted({color for color in COMMON_COLORS if re.search(rf"\b{color}\b", text.lower())})
    if len(matched) < 2:
        return {"passed": False, "reason": f"colors named: {matched}"}
    return {"passed": True, "colors": matched}


def run_mlx(path: Path) -> tuple[str, int]:
    import mlx.core as mx

    apply_qwen4_mlx_compat()
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    mx.set_default_device(mx.gpu)
    config = json.loads((path / "config.json").read_text())
    quant = config["quantization"]
    if (quant["bits"], quant["group_size"]) != (4, 64):
        raise ValueError("expected MLX 4-bit group-64 weights")
    model, processor = load(str(path), strict=True)
    prompt = apply_chat_template(processor, config, PROMPT)
    result = generate(
        model, processor, prompt, max_tokens=MAX_TOKENS, temperature=0.0,
        skip_special_tokens=True, verbose=False,
    )
    return result.text, result.generation_tokens


def run_gguf(
    path: Path, server: Path, log: Path, *, expected_model_name: str | None = None
) -> tuple[str, int]:
    import gguf

    reader = gguf.GGUFReader(path)
    file_type = reader.get_field("general.file_type")
    if file_type is None or file_type.contents() != gguf.LlamaFileType.MOSTLY_Q4_K_M:
        raise ValueError("expected a Q4_K_M GGUF")
    if expected_model_name is not None:
        model_name = reader.get_field("general.name")
        actual_name = model_name.contents() if model_name is not None else None
        if actual_name != expected_model_name:
            raise ValueError(
                f"expected GGUF general.name {expected_model_name!r}, got {actual_name!r}"
            )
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
            # The 34 GiB GGUF can take more than five minutes to page in
            # from external scratch before the server reports readiness.
            deadline = time.monotonic() + 900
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
                    # a 33 GiB Metal teardown does not always beat a short grace
                    process.wait(timeout=120)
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
    parser.add_argument("--expected-model-name", default=None)
    args = parser.parse_args()
    machine = studio_model()
    start = time.monotonic()
    if args.backend == "mlx":
        text, tokens = run_mlx(args.model.resolve())
    else:
        log = args.receipt.with_suffix(".server.log")
        text, tokens = run_gguf(
            args.model.resolve(),
            args.llama_server,
            log,
            expected_model_name=args.expected_model_name,
        )
    if not isinstance(text, str) or not 0 < tokens <= MAX_TOKENS:
        raise RuntimeError(f"{args.backend}: no completion within token budget")
    check = coherence(text)
    if not check["passed"]:
        print(f"{args.backend}: completion failed the coherence check: {text!r}", file=sys.stderr)
        raise RuntimeError(f"{args.backend}: {check['reason']}")
    evidence = {
        "backend": args.backend, "device": "Metal", "machine": machine,
        "macos": platform.mac_ver()[0], "arch": platform.machine(), "prompt": PROMPT,
        "completion": text, "completion_tokens": tokens, "crashes": 0,
        "coherence": check, "seconds": round(time.monotonic() - start, 3),
    }
    args.receipt.write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence))


if __name__ == "__main__":
    main()
