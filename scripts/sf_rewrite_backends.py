"""Local, inference-only model arms for sf_self_rewrite (no model-authored code)."""
from __future__ import annotations

import hashlib
import math
import re
import tempfile
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch


class Refused(ValueError):
    """The requested operation would not be a valid session measurement."""


@dataclass(frozen=True)
class ModelScale:
    family: str
    billions: int


# Classify by runtime metadata AND stored parameter count, never a model/path
# name or the number of active experts. 30B-Dense includes the 27B checkpoint.
ARCHITECTURES = {
    "qwen4_moe": "qwen4_moe", "qwen4_moe_text": "qwen4_moe", "qwen4exp": "qwen4_moe",
    "qwen3_5": "qwen3_5", "qwen3_5_text": "qwen3_5", "qwen35": "qwen3_5",
    "gemma4_unified": "gemma4_unified", "gemma4_unified_text": "gemma4_unified",
    "gemma4": "gemma4_unified",  # GGUF's unified text tower uses gemma4
}
SCALES = {
    "qwen4_moe": ((33, 38, 35),),
    "qwen3_5": ((8, 10, 9), (25, 32, 30)),
    "gemma4_unified": ((11, 13, 12),),
}


def model_scale(architecture: str, parameters: int) -> ModelScale:
    family = ARCHITECTURES.get(architecture)
    for lo, hi, label in SCALES.get(family, ()):
        if lo * 10**9 <= parameters <= hi * 10**9:
            return ModelScale(family, label)
    raise Refused(f"unsupported architecture/total parameter count: {architecture}, {parameters:,}")


ARM_CACHE_LIMIT = 4


def arm_key(path: Path, replacements) -> str:
    """Content address for an armed GGUF: one staging per identical edit.

    A session arms the same ``edit.after`` several times (safety gates,
    paired GENERATE turns, the reserved holdout) and staging rewrites the
    whole multi-GB file each time. Identical replacement tensors produce a
    byte-identical GGUF, so the staged file is keyed on the base file's
    identity and every replacement's name, dtype, shape and bytes.
    """
    import numpy as np

    stat = Path(path).stat()
    sha = hashlib.sha256()
    sha.update(str(Path(path).resolve()).encode())
    sha.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
    for name in sorted(replacements):
        arr = np.ascontiguousarray(replacements[name].detach().cpu().numpy())
        sha.update(name.encode())
        sha.update(str(arr.dtype).encode())
        sha.update(repr(arr.shape).encode())
        sha.update(memoryview(arr))
    return sha.hexdigest()


def require_cross_scale(editor: ModelScale, target: ModelScale) -> None:
    if editor != ModelScale("qwen4_moe", 35) or target not in {
        ModelScale("qwen3_5", 9), ModelScale("gemma4_unified", 12),
    }:
        raise Refused("cross-scale policy: only Qwen4-MoE 35B may edit Qwen3.5 9B or Gemma4 Unified 12B")


# Exact block paths exclude embeddings, final norms, logits, routers, and
# packed expert arrays. GGUF projections use llama.cpp's native names/shapes.
HF_MATRIX = re.compile(
    r"(?:[\w]+\.)*layers\.\d+\.(?:"
    r"self_attn\.[qkvo]_proj|mlp\.(?:shared_expert\.)?(?:up|gate|down)_proj)\.weight"
)
GGUF_MATRIX = re.compile(r"blk\.\d+\.(?:attn_[qkvo]|attn_output|ffn_(?:up|gate|down)(?:_shexp)?)\.weight")
HF_DT = re.compile(r"(?:[\w]+\.)*layers\.\d+\.linear_attn\.dt_bias")
GGUF_DT = re.compile(r"blk\.\d+\.ssm_dt\.(?:bias|weight)")


def tensor_role(name: str, shape: tuple[int, ...], scale: ModelScale, *, gguf: bool) -> str | None:
    if len(shape) == 2 and min(shape) >= 2 and (GGUF_MATRIX if gguf else HF_MATRIX).fullmatch(name):
        return "rank1"
    if (scale.family.startswith("qwen") and len(shape) == 1 and shape[0] > 0
            and (GGUF_DT if gguf else HF_DT).fullmatch(name)):
        return "dt_bias"
    return None


@dataclass(frozen=True)
class Generation:
    text: str
    cut: bool


def top_logits(logits: torch.Tensor) -> list[dict]:
    if logits.ndim != 1 or not logits.numel() or not logits.isfinite().all():
        raise Refused("invalid next-token logits")
    values, ids = logits.float().log_softmax(dim=-1).topk(min(5, logits.numel()))
    return [{"id": i, "logprob": v} for i, v in zip(ids.tolist(), values.tolist(), strict=True)]


class HFBackend:
    """Transformers, from local unquantized weights. Restores only touched tensors."""

    def __init__(self, path: Path, *, device: str, context: int):
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        config = AutoConfig.from_pretrained(path, trust_remote_code=False, local_files_only=True)
        arch = config.model_type
        if arch not in ARCHITECTURES or arch in {"gemma4", "qwen35", "qwen4exp"}:
            raise Refused(f"unsupported HF architecture: {arch}")
        if getattr(config, "quantization_config", None):
            raise Refused("use a floating-point HF checkpoint or the GGUF backend")
        kwargs = dict(trust_remote_code=False, local_files_only=True, dtype="auto")
        try:
            self.model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
        except ValueError:
            # Composite HF configs are registered as image/text generators. We
            # deliberately pass text only and never enable remote model code.
            from transformers import AutoModelForImageTextToText

            self.model = AutoModelForImageTextToText.from_pretrained(path, **kwargs)
        self.model = self.model.eval().requires_grad_(False).to(device)
        self.params = dict(self.model.named_parameters())
        self.scale = model_scale(arch, sum(p.numel() for p in self.params.values()))
        self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=False, local_files_only=True)
        text_config = getattr(config, "text_config", config)
        model_limit = getattr(text_config, "max_position_embeddings", None)
        self.context = min(context, model_limit) if isinstance(model_limit, int) else context
        self.active = False

    def targets(self) -> dict[str, tuple[str, tuple[int, ...]]]:
        result = {}
        for name, p in self.params.items():
            shape = tuple(p.shape)
            role = tensor_role(name, shape, self.scale, gguf=False)
            if role and p.is_floating_point():
                result[name] = (role, shape)
        return result

    def weight(self, name: str) -> torch.Tensor:
        return self.params[name].detach().to(device="cpu", copy=True)

    def materialize(self, name: str, value: torch.Tensor) -> torch.Tensor:
        return value.to(dtype=self.params[name].dtype)

    @contextmanager
    def arm(self, replacements):
        if self.active:
            raise Refused("model arms may not overlap")
        originals = {}
        self.active = True
        try:
            with torch.no_grad():
                for name, value in replacements.items():
                    originals[name] = self.weight(name)
                    self.params[name].copy_(value)
            yield self
        finally:
            try:
                with torch.no_grad():
                    for name, value in originals.items():
                        self.params[name].copy_(value)
            finally:
                self.active = False

    def _ids(self, prompt: str, chat: bool):
        if chat:
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
            )
        return self.tokenizer(prompt, return_tensors="pt", add_special_tokens=not chat)

    def token_count(self, prompt: str, *, chat: bool = False) -> int:
        return self._ids(prompt, chat)["input_ids"].shape[-1]

    @torch.inference_mode()
    def read(self, prompt: str) -> list[dict]:
        ids = self._ids(prompt, False)
        if not 0 < ids["input_ids"].shape[-1] <= self.context:
            raise Refused("HF diagnostic prompt is empty or exceeds model context")
        device = self.model.get_input_embeddings().weight.device
        logits = self.model(**ids.to(device), use_cache=False, logits_to_keep=1).logits[0, -1]
        return top_logits(logits)

    @torch.inference_mode()
    def complete(self, prompt: str, *, seed: int, tokens: int, sample: bool, chat: bool) -> Generation:
        ids = self._ids(prompt, chat)
        length = ids["input_ids"].shape[-1]
        if length + tokens > self.context:
            raise Refused("HF prompt plus generation budget exceeds model context; never truncated")
        device = self.model.get_input_embeddings().weight.device
        # Restore CPU/CUDA RNG after each arm. CUDA may be None or initialized
        # on several devices; fork_rng must cover every CUDA generator seeded.
        devices = list(range(torch.cuda.device_count())) if device.type == "cuda" else []
        if sample and device.type not in {"cpu", "cuda"}:
            raise Refused("seed-paired HF sampling requires CPU or CUDA")
        options = dict(do_sample=True, temperature=0.6, top_k=20, top_p=0.95) if sample else {
            "do_sample": False, "temperature": None, "top_k": None, "top_p": None,
        }
        with torch.random.fork_rng(devices=devices):
            if sample:
                torch.random.default_generator.manual_seed(seed)
                if devices:
                    torch.cuda.manual_seed_all(seed)
            output = self.model.generate(**ids.to(device), max_new_tokens=tokens, **options)
        added = output[0, length:]
        eos = self.model.generation_config.eos_token_id
        ends = eos if isinstance(eos, list) else [eos]
        cut = len(added) >= tokens and int(added[-1]) not in ends
        return Generation(self.tokenizer.decode(added, skip_special_tokens=True), cut)


class LlamaCppBackend:
    """Real llama.cpp inference through llama-cpp-python and an isolated GGUF arm.

    Quantized *untouched* tensors stream through unchanged. A touched tensor
    is dequantized and written as FP32, never requantized (edit washout). This
    is a measurement checkpoint, not a fast LoRA serving path; budget scratch
    space for ARM_CACHE_LIMIT armed variants beside the base model. Input
    GGUFs are read-only and never overwritten.
    """

    def __init__(self, path: Path, *, gpu_layers: int, context: int, scratch: Path | None = None):
        import gguf
        from llama_cpp import Llama

        self.gguf, self.llama = gguf, Llama
        self.path, self.gpu_layers, self.scratch = path, gpu_layers, scratch
        self.reader = gguf.GGUFReader(path)
        fields = self.reader.fields
        split = fields.get("split.count")
        if split is not None and split.contents() > 1:
            raise Refused("merge split GGUF shards before starting a session")
        if self.reader.endianess != gguf.GGUFEndian.LITTLE:
            raise Refused("only native little-endian GGUF is supported")
        self.arch = fields["general.architecture"].contents()
        kind = fields.get("general.type")
        if kind is not None and kind.contents() != "model":
            raise Refused("a base model GGUF is required, not an adapter or projector")
        self.rows = {row.name: row for row in self.reader.tensors}
        self.scale = model_scale(self.arch, sum(math.prod(map(int, row.shape)) for row in self.rows.values()))
        limit = fields.get(f"{self.arch}.context_length")
        self.context = min(context, int(limit.contents())) if limit else context
        self.runtime = None
        self._armed = OrderedDict()

    def targets(self) -> dict[str, tuple[str, tuple[int, ...]]]:
        result = {}
        for name, row in self.rows.items():
            shape = tuple(map(int, reversed(row.shape)))
            role = tensor_role(name, shape, self.scale, gguf=True)
            if role:
                result[name] = (role, shape)
        return result

    def weight(self, name: str) -> torch.Tensor:
        row = self.rows[name]
        return torch.from_numpy(self.gguf.dequantize(row.data, row.tensor_type).copy())

    def materialize(self, name: str, value: torch.Tensor) -> torch.Tensor:
        return value.to(dtype=torch.float32)

    def _stage(self, path: Path, replacements) -> None:
        writer = self.gguf.GGUFWriter(path, self.arch)
        try:
            for key, field in self.reader.fields.items():
                if key.startswith(("GGUF.", "split.")) or key == "general.architecture":
                    continue
                if key == "general.alignment":
                    writer.add_custom_alignment(int(field.contents()))
                else:
                    writer.add_key_value(key, field.contents(), field.types[0],
                                         field.types[-1] if len(field.types) > 1 else None)
            for name, row in self.rows.items():
                if name in replacements:
                    data = replacements[name].contiguous().numpy()
                    writer.add_tensor_info(name, data.shape, data.dtype, data.nbytes)
                else:
                    writer.add_tensor_info(name, row.data.shape, row.data.dtype, row.n_bytes, row.tensor_type)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_ti_data_to_file()
            for name, row in self.rows.items():
                data = replacements[name].contiguous().numpy() if name in replacements else row.data
                writer.write_tensor_data(data)
        finally:
            writer.close()

    def _staged_path(self, replacements) -> Path:
        """One staged file per distinct edit, reused for the backend's life.

        Arms never overlap, so a cached file is only read while no arm is
        active. A Least-recently-used bound of ``ARM_CACHE_LIMIT`` armed
        variants caps scratch use at a few models.
        """
        # __init__ sets _armed; setdefault covers __new__-built engines.
        armed = self.__dict__.setdefault("_armed", OrderedDict())
        key = arm_key(self.path, replacements)
        if key in armed:
            armed.move_to_end(key)
            return armed[key][1]
        directory = tempfile.TemporaryDirectory(prefix="sf-rewrite-", dir=self.scratch)
        path = Path(directory.name) / "arm.gguf"
        try:
            self._stage(path, replacements)
        except BaseException:
            directory.cleanup()
            raise
        armed[key] = (directory, path)
        while len(armed) > ARM_CACHE_LIMIT:
            _, (evicted, _) = armed.popitem(last=False)
            evicted.cleanup()
        return path

    @contextmanager
    def arm(self, replacements):
        if self.runtime is not None:
            raise Refused("model arms may not overlap")
        path = self._staged_path(replacements) if replacements else self.path
        self.runtime = self.llama(model_path=str(path), n_ctx=self.context,
                                  n_gpu_layers=self.gpu_layers, verbose=False)
        try:
            yield self
        finally:
            try:
                self.runtime.close()
            finally:
                self.runtime = None

    def _ids(self, prompt: str) -> list[int]:
        return self.runtime.tokenize(prompt.encode(), add_bos=True, special=False)

    def token_count(self, prompt: str, *, chat: bool = False) -> int:
        if chat:
            raise Refused("use the runtime's chat prompt count from the completion receipt")
        return len(self._ids(prompt))

    def read(self, prompt: str) -> list[dict]:
        import numpy as np

        runtime = self.runtime
        ids = self._ids(prompt)
        if not 0 < len(ids) <= self.context:
            raise Refused("GGUF diagnostic prompt is empty or exceeds model context")
        runtime.reset()
        try:
            runtime.eval(ids)
            logits = runtime._ctx.get_logits_ith(-1)
            if not logits:
                raise Refused("llama.cpp did not expose next-token logits")
            return top_logits(torch.from_numpy(np.ctypeslib.as_array(logits, shape=(runtime.n_vocab(),)).copy()))
        finally:
            runtime.reset()

    def complete(self, prompt: str, *, seed: int, tokens: int, sample: bool, chat: bool) -> Generation:
        runtime = self.runtime
        options = dict(seed=seed, max_tokens=tokens, temperature=0.6 if sample else 0.0,
                       top_k=20, top_p=0.95)
        if chat:
            if not runtime.metadata.get("tokenizer.chat_template"):
                raise Refused("GGUF chat inference requires tokenizer.chat_template")
            result = runtime.create_chat_completion(messages=[{"role": "user", "content": prompt}], **options)
            text = result["choices"][0]["message"]["content"]
        else:
            ids = self._ids(prompt)
            if len(ids) + tokens > self.context:
                raise Refused("GGUF prompt plus generation budget exceeds model context; never truncated")
            result = runtime.create_completion(ids, **options)
            text = result["choices"][0]["text"]
        if result["usage"]["prompt_tokens"] + tokens > self.context:
            raise Refused("llama.cpp clipped the requested generation budget")
        return Generation(text or "", result["choices"][0]["finish_reason"] == "length")
