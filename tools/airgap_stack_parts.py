#!/usr/bin/env python3
"""The processes tools/airgap_stack_smoke.py starts inside its network namespace.

    airgap_stack_parts.py engine MODEL_DIR PORT PROMPT_LOG   SelfForge serving a model
    airgap_stack_parts.py ask URL MODEL PROMPT               one completion, for timing
    airgap_stack_parts.py darkhorse MEMORY_URL DOOR_URL      one Darkhorse turn

Each runs its project's own code: SelfForge's Transformers backend, and
Darkhorse's Remnic client and NeuralSplice backend.
"""

import asyncio
import http.server
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = "selfforge-tiny"
CONTEXT = 4096
FACT = "The Tamarind lighthouse keeps its spare lamp in the north cellar."
QUESTION = "Where is the Tamarind lighthouse spare lamp?"


def make_model(path: Path) -> None:
    """A small random Qwen3 with a byte tokenizer. Its answers mean nothing, but they repeat."""
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {token: i for i, token in enumerate(["<pad>", "<bos>", "<eos>", *alphabet])}
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="<pad>", bos_token="<bos>",
                            eos_token="<eos>").save_pretrained(path)
    torch.manual_seed(16)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=CONTEXT,
        pad_token_id=0, bos_token_id=1, eos_token_id=2))
    # Random weights could pick one of these first and answer nothing.
    model.generation_config.suppress_tokens = [0, 1, 2]
    model.save_pretrained(path)


def serve_engine(path: Path, port: int, prompt_log: Path) -> None:
    """SelfForge's HFBackend behind the llama.cpp-shaped HTTP API NeuralSplice reads."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from sf_rewrite_backends import HFBackend
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # The constructor only takes published model sizes, so set the fields it would.
    backend = HFBackend.__new__(HFBackend)
    backend.model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True).eval()
    backend.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    backend.context = CONTEXT
    lock = threading.Lock()

    class Engine(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            replies = {"/health": {"status": "ok"},
                       "/v1/models": {"object": "list", "data": [{"id": MODEL, "object": "model"}]}}
            if self.path in replies:
                self.reply(json.dumps(replies[self.path]).encode())
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/v1/chat/completions":
                prompt = "\n".join(f"{m['role']}: {m['content']}" for m in request["messages"])
            elif self.path == "/v1/completions":
                prompt = request["prompt"]
            else:
                self.send_error(404)
                return
            tokens = int(request.get("max_tokens") or 1)
            with lock:
                with prompt_log.open("a", encoding="utf-8") as log:
                    log.write(json.dumps(prompt) + "\n")
                size = backend.token_count(prompt)
                started = time.perf_counter()
                text = backend.complete(prompt, seed=0, tokens=tokens, sample=False, chat=False).text
                elapsed_ms = (time.perf_counter() - started) * 1000
            usage = {"prompt_tokens": size, "completion_tokens": tokens, "total_tokens": size + tokens}
            if request.get("stream"):
                chunks = [{"model": MODEL, "choices": [{"index": 0, "delta": {"content": text}}]},
                          {"model": MODEL, "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                           "usage": usage}]
                events = [json.dumps(chunk) for chunk in chunks] + ["[DONE]"]
                self.reply("".join(f"data: {event}\n\n" for event in events).encode(), "text/event-stream")
                return
            self.reply(json.dumps({
                "model": MODEL, "usage": usage,
                "choices": [{"index": 0, "text": text, "finish_reason": "length",
                             "message": {"role": "assistant", "content": text}}],
                # One generate() call does both legs, so the prompt's time is in here too.
                "timings": {"cache_n": 0, "prompt_n": size, "predicted_n": tokens, "predicted_ms": elapsed_ms},
            }).encode())

        def reply(self, body: bytes, content_type: str = "application/json") -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: object) -> None:
            pass

    http.server.ThreadingHTTPServer(("127.0.0.1", port), Engine).serve_forever()


def ask(url: str, model: str, prompt: str) -> str:
    body = {"model": model, "max_tokens": 8, "temperature": 0, "stream": True,
            "messages": [{"role": "user", "content": prompt}]}
    request = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        lines = [line.decode().strip() for line in response]
    if "data: [DONE]" not in lines:
        raise SystemExit(f"{url} closed the stream before [DONE]")
    chunks = [json.loads(line[6:]) for line in lines if line.startswith("data: {")]
    text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c.get("choices"))
    if not text:
        raise SystemExit(f"{url} answered with no text")
    return text


def darkhorse_turn(memory_url: str, door_url: str) -> dict:
    """What Darkhorse does for a chat turn: recall, ask the local model, observe."""
    from darkhorse.core.memory import Remnic
    from darkhorse.engine.endpoint import SpliceBackend
    from darkhorse.engine.settings import BackendSettings

    session = "airgap-stack"
    memory = Remnic(memory_url, os.environ["REMNIC_AUTH_TOKEN"], call_timeout=30)
    if not memory.probe():
        raise SystemExit("Darkhorse's health check of Remnic failed")
    stored = memory.store(FACT, "fact", session)
    context = memory.recall(QUESTION, session)["context"]
    if FACT not in context:
        raise SystemExit("Darkhorse did not recall the fact it stored in Remnic")

    async def answer() -> tuple[str, str]:
        backend = SpliceBackend("splice", BackendSettings(
            base_url=f"{door_url}/v1", models={"assistant": "darkhorse/assistant"}))
        await backend.refresh()
        model = backend.served_model("assistant")
        if not backend.on_device or not backend.is_serving(model):
            raise SystemExit(f"Darkhorse found no local model on the NeuralSplice door (got {model!r})")
        payload = {"model": model, "max_tokens": 8, "temperature": 0, "stream": True, "messages": [
            {"role": "system", "content": context},
            {"role": "user", "content": QUESTION}]}
        text = ""
        async for chunk in backend.complete("assistant", payload):
            for choice in chunk.get("choices", ()):
                text += choice.get("delta", {}).get("content") or ""
        return model, text

    model, text = asyncio.run(answer())
    if not text:
        raise SystemExit("Darkhorse got no text back through the NeuralSplice door")
    memory.observe(session, QUESTION, text)
    return {"memory_status": stored.get("status"), "recalled_characters": len(context), "model": model,
            "answer_characters": len(text)}


def main(argv: list[str]) -> None:
    part, *args = argv
    if part == "engine":
        serve_engine(Path(args[0]), int(args[1]), Path(args[2]))
    elif part == "ask":
        ask(*args)
    elif part == "darkhorse":
        print(json.dumps(darkhorse_turn(*args)))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
