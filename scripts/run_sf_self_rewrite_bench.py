#!/usr/bin/env python3
"""Run the WB #382 sealed self-rewrite experiment on CloudRift or Colab.

Use a CUDA llama-server build that supports both checkpoint architectures and
request-scoped LoRA. Stage two local, single-file Q4_K_M checkpoints and install
PyTorch and gguf (see requirements.txt). No model is downloaded by this script.

  python scripts/run_sf_self_rewrite_bench.py --llama-server /opt/llama/bin/llama-server \
    --editor /models/SelfForge-35B-Gen8.1-Q4_K_M.gguf \
    --target /models/SelfForge-9B-Q4_K_M.gguf \
    --practice practice.json --holdout reserved.json --out /results/rewrite-01

SelfForge-12B is also supported. For a smaller Colab GPU, lower either
--editor-gpu-layers or --target-gpu-layers to keep some layers in host RAM.
The 41.7 GB estimate for 35B+9B is for weights, not KV/compute buffers; reserve
headroom for both servers, and stage large files on local disk if possible.
Practice/holdout files use the sf_self_rewrite.py case format and split policy.
Keep the holdout and its single-use claim on persistent storage across runs.

This is the projection-only runtime LoRA arm: an additive GDN bias vector is
not a llama-server LoRA, so dt_offset must be null. Base, edit, and the three
placebos share one Q4_K_M target server after SUBMIT, with caching disabled and
one active adapter (or none) per request. Only acceptance exports an adapter.
receipts.jsonl contains token counts, latency, arm/seed attribution and gate
results, not prompts, case answers or editor scratchpad text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import subprocess
import tempfile
import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

import sf_self_rewrite as rewrite
from sf_rewrite_backends import GGUFWeights, Generation, Refused

SCHEMA = "sf-self-rewrite-bench/1"
HTTP = build_opener(ProxyHandler({}))  # model prompts never go through an HTTP proxy


class Receipt:
    def __init__(self, stream):
        self.stream = stream

    def __call__(self, event, **fields):
        self.stream.write(json.dumps({"schema": SCHEMA, "event": event, **fields}, allow_nan=False) + "\n")
        self.stream.flush()


class Rank1Arm(dict):
    """Gate-visible effective weight and the exact FP32 factors sent to llama.cpp."""

    def __init__(self, backend, name, base, direction, row):
        self.a = row.float().reshape(1, -1).contiguous()
        self.b = direction.float().reshape(-1, 1).contiguous()
        self.name = name
        self.label = "candidate"
        weight = rewrite.checked_replacement(backend, name, base, base + self.b @ self.a)
        super().__init__({name: weight})
        sha = hashlib.sha256(json.dumps([name, list(self.a.shape), list(self.b.shape)]).encode())
        for factor in (self.a, self.b):
            sha.update(factor.numpy().tobytes())
        self.key = sha.hexdigest()

    def write(self, path, gguf, arch):
        writer = gguf.GGUFWriter(path, arch)
        try:
            writer.add_type("adapter")
            writer.add_string("adapter.type", "lora")
            writer.add_float32("adapter.lora.alpha", 1.0)  # alpha / rank = 1
            writer.add_tensor(self.name + ".lora_a", self.a.numpy())
            writer.add_tensor(self.name + ".lora_b", self.b.numpy())
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()


def local_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def server_command(binary, model, *, context, gpu_layers, port, adapters):
    cmd = [str(binary), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
           "--ctx-size", str(context), "--gpu-layers", "all" if gpu_layers == -1 else str(gpu_layers),
           "--parallel", "1", "--no-context-shift", "--cache-ram", "0", "--jinja"]
    if adapters:
        cmd.extend(["--lora-scaled", ",".join(f"{path}:1" for path in adapters), "--lora-init-without-apply"])
    return cmd


class Server:
    def __init__(self, binary, model, *, context, gpu_layers, adapters, log, remaining, startup_timeout):
        self.remaining = remaining
        port = local_port()
        self.url = f"http://127.0.0.1:{port}"
        cmd = server_command(binary, model, context=context, gpu_layers=gpu_layers, port=port, adapters=adapters)
        # CLI flags, not inherited llama-server defaults, define the experiment.
        env = {key: value for key, value in os.environ.items() if not key.startswith("LLAMA_ARG_")}
        with log.open("xb") as stream:
            self.proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL,
                                         stdout=stream, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + min(startup_timeout, remaining())
            for _ in range(math.ceil(startup_timeout / 0.25) + 1):
                budget = deadline - time.monotonic()
                if budget <= 0 or self.proc.poll() is not None:
                    break
                try:
                    if self.request("/health", timeout=min(1.0, budget))["status"] == "ok":
                        return
                except Refused:
                    time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))
            raise Refused(f"llama-server did not start; see {log.name}")
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)

    def request(self, path, payload=None, *, timeout=300.0):
        budget = min(timeout, self.remaining())
        if budget <= 0:
            raise Refused("session wall budget expired")
        req = Request(self.url + path, data=None if payload is None else json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
        try:
            with HTTP.open(req, timeout=budget) as response:
                return json.load(response)
        except (URLError, TimeoutError) as exc:
            raise Refused(f"llama-server {path}: {exc}") from exc


class ServerBackend(GGUFWeights):
    def __init__(self, path, *, context, gpu_layers, binary, role, out, scratch, emit, startup_timeout):
        super().__init__(path, context=context)
        file_type = self.reader.fields.get("general.file_type")
        if file_type is None or file_type.contents() != self.gguf.LlamaFileType.MOSTLY_Q4_K_M:
            raise Refused(f"{role} must be a Q4_K_M GGUF")
        if "tokenizer.chat_template" not in self.reader.fields:
            raise Refused(f"{role} GGUF requires a chat template")
        self.binary, self.role, self.out, self.scratch = binary, role, out, scratch
        self.emit, self.gpu_layers, self.startup_timeout = emit, gpu_layers, startup_timeout
        self.server = None
        self.launches = 0
        self.ids = {}
        self.active = False
        self.arm_label, self.adapter = "base", None
        self.stage = "search"
        self.last_tokens = None

    def rank1_replacements(self, name, base, direction, row):
        return Rank1Arm(self, name, base, direction, row)

    def targets(self):
        return {name: desc for name, desc in super().targets().items() if desc[0] == "rank1"}

    def describe(self):
        return {**asdict(self.scale), "architecture": self.arch, "file": self.path.name,
                "bytes": self.path.stat().st_size, "quantization": "Q4_K_M", "context": self.context,
                "gpu_layers": self.gpu_layers}

    def close(self):
        if self.server is not None:
            self.server.close()
            self.server = None
        self.ids = {}
        self.last_tokens = None

    def preload(self, *arms):
        if self.active:
            raise Refused("cannot reload a live server arm")
        bank = {arm.key: arm for arm in arms}
        if self.server is not None and bank.keys() == self.ids.keys():
            return
        self.close()
        self.launches += 1
        log = self.out / f"{self.role}-server-{self.launches}.log"
        paths = {key: self.scratch / f"{key}.gguf" for key in bank}
        for key, arm in bank.items():
            if not paths[key].exists():
                arm.write(paths[key], self.gguf, self.arch)
        start = time.monotonic()
        self.server = Server(self.binary, self.path, context=self.context, gpu_layers=self.gpu_layers,
                             adapters=paths.values(), log=log, remaining=self.remaining,
                             startup_timeout=self.startup_timeout)
        if bank:
            entries = self.server.request("/lora-adapters")
            actual = {Path(entry["path"]).name: entry["id"] for entry in entries if entry["scale"] == 0.0}
            if set(actual) != {path.name for path in paths.values()}:
                raise Refused("server did not register the expected disabled adapters")
            self.ids = {key: actual[path.name] for key, path in paths.items()}
        self.emit("server_ready", role=self.role, launch=self.launches, stage=self.stage,
                  log=log.name, elapsed_s=time.monotonic() - start, adapters=list(bank))

    @contextmanager
    def arm(self, replacements):
        if self.active:
            raise Refused("model arms may not overlap")
        if replacements and not isinstance(replacements, Rank1Arm):
            raise Refused("llama-server only measures runtime rank-1 projection adapters")
        if self.server is None or (replacements and replacements.key not in self.ids):
            self.preload(*([replacements] if replacements else []))
        self.arm_label = replacements.label if replacements else "base"
        self.adapter = replacements.key if replacements else None
        self.active = True
        try:
            yield self
        finally:
            self.active = False

    def _ids(self, prompt):
        if self.last_tokens is None or self.last_tokens[0] != prompt:
            result = self.server.request("/tokenize", {"content": prompt, "add_special": True})
            self.last_tokens = (prompt, result["tokens"])
        return self.last_tokens[1]

    def token_count(self, prompt):
        return len(self._ids(prompt))

    def _request(self, prompt, *, seed, tokens, sample, chat, diagnostic=False):
        lora = [] if self.adapter is None else [{"id": self.ids[self.adapter], "scale": 1.0}]
        payload = dict(seed=seed, temperature=0.6 if sample else 0.0, top_k=20, top_p=0.95,
                       cache_prompt=False, stream=False, lora=lora)
        if chat:
            route = "/v1/chat/completions"
            payload.update(messages=[{"role": "user", "content": prompt}], max_tokens=tokens)
        else:
            route = "/completion"
            ids = self._ids(prompt)
            if len(ids) + tokens > self.context:
                raise Refused("GGUF prompt plus generation budget exceeds model context")
            payload.update(prompt=ids, n_predict=tokens)
        if diagnostic:
            payload.update(temperature=-1, n_probs=5, post_sampling_probs=False)
        start = time.monotonic()
        result = self.server.request(route, payload)
        if chat:
            usage, choice = result["usage"], result["choices"][0]
            count, generated = usage["prompt_tokens"], usage["completion_tokens"]
            text, cut = choice["message"].get("content"), choice["finish_reason"] == "length"
        else:
            count, generated = result["tokens_evaluated"], result["tokens_predicted"]
            if result["truncated"] or count != len(ids):
                raise Refused("llama-server did not evaluate the entire tokenized prompt")
            text, cut = result["content"], result["stop_type"] == "limit"
        if count + tokens > self.context:
            raise Refused("llama-server clipped the requested generation budget")
        self.emit("inference", role=self.role, stage=self.stage, launch=self.launches, arm=self.arm_label,
                  adapter=self.adapter, seed=seed, sample=sample, kind="read" if diagnostic else "generate",
                  prompt_tokens=count, generated_tokens=generated, cut=cut, elapsed_s=time.monotonic() - start)
        return result, Generation(text or "", cut)

    def read(self, prompt):
        result, _ = self._request(prompt, seed=0, tokens=1, sample=False, chat=False, diagnostic=True)
        return [{"id": p["id"], "logprob": p["logprob"]}
                for p in result["completion_probabilities"][0]["top_logprobs"]]

    def complete(self, prompt, *, seed, tokens, sample, chat):
        return self._request(prompt, seed=seed, tokens=tokens, sample=sample, chat=chat)[1]


class BenchSession(rewrite.Session):
    protocol = rewrite.PROTOCOL.replace(
        "On Qwen only, optionally apply the same\nbounded nonzero dt_bias offset to all supported GDN layers; never on Gemma.",
        "For this runtime projection-only bench, always set dt_offset to null.",
    )

    def act(self, action):
        if action["action"] == "SAVE" and action["dt_offset"] is not None:
            raise Refused("runtime LoRA does not support additive dt_bias edits; use dt_offset: null")
        return super().act(action)

    def safety_gates(self, edit):
        self.editor.close()
        self.target.stage = "evaluation"
        controls = {}
        for seed in rewrite.GATE_SEEDS:
            self.check()
            arm, geometry = rewrite.placebo(self.target, edit, seed)
            arm.label = f"placebo:{seed}"
            controls[seed] = arm, geometry
        self.target.preload(edit.after, *(arm for arm, _ in controls.values()))
        return rewrite.run_safety_gates(self.target, edit, replication=self.replication, tokens=self.limits.tokens,
                                        check=self.check, control=lambda _target, _edit, seed: controls[seed])


def run(args, emit, scratch):
    limits = rewrite.Limits(**{name: getattr(args, name) for name in asdict(rewrite.Limits())})
    context = rewrite.integer(args.context, 6144, 131072, "context")
    startup = rewrite.integer(args.startup_timeout, 1, 900, "server startup timeout")
    practice = rewrite.load_cases(args.practice, minimum=rewrite.MIN_PRACTICE)
    holdout = rewrite.ReservedHoldout(args.holdout, practice)
    version = subprocess.run([str(args.llama_server), "--version"], check=True, timeout=15,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout.strip()
    with ExitStack() as stack:
        models = {}
        for role in ("editor", "target"):
            layers = rewrite.integer(getattr(args, f"{role}_gpu_layers"), -1, 1000, f"{role} gpu layers")
            model = ServerBackend(getattr(args, role), context=context, gpu_layers=layers, binary=args.llama_server,
                                  role=role, out=args.out, scratch=scratch, emit=emit, startup_timeout=startup)
            models[role] = model
            stack.callback(model.close)
        editor, target = models["editor"], models["target"]
        session = BenchSession(editor, target, practice, holdout, limits)
        for model in models.values():
            model.remaining = lambda: session.deadline - time.monotonic()
        emit("run", editor=editor.describe(), target=target.describe(), llama_server=version,
             seeds=list(rewrite.GATE_SEEDS), limits=asdict(limits), holdout_commitment=holdout.commitment)
        receipt, accepted = session.run()
        if accepted is not None:
            adapter = args.out / "accepted.gguf"
            accepted.after.write(adapter, target.gguf, target.arch)
            receipt.update(artifact=adapter.name, adapter_digest=accepted.after.key)
        emit("result", session=receipt)
        return 0 if receipt["verdict"] in {"accepted", "withdrawn"} else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("llama-server", "editor", "target", "practice", "holdout", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--editor-gpu-layers", type=int, default=-1)
    parser.add_argument("--target-gpu-layers", type=int, default=-1)
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--startup-timeout", type=int, default=180)
    for name, value in asdict(rewrite.Limits()).items():
        parser.add_argument(f"--{name}", type=int, default=value)
    args = parser.parse_args(argv)
    try:
        args.llama_server = args.llama_server.resolve(strict=True)
        args.out.mkdir(mode=0o700)
    except OSError as exc:
        parser.exit(2, f"refused: {exc}\n")
    # Default local temp paths do not inherit punctuation from the --out/Drive
    # location (the llama-server --lora-scaled argument uses ':' and ',').
    with (args.out / "receipts.jsonl").open("x", encoding="utf-8") as output, \
            tempfile.TemporaryDirectory(prefix="sf-live-") as temp:
        emit = Receipt(output)
        try:
            code = run(args, emit, Path(temp))
        except (OSError, ValueError, RuntimeError, ImportError, subprocess.SubprocessError, KeyError) as exc:
            emit("result", session={"verdict": "refused", "reason": str(exc)})
            code = 2
    print(args.out / "receipts.jsonl")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
