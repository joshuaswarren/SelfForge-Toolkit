"""Muse-Glimmer route8: calibrate a text RL adapter, then gate export on images (#127)."""
from __future__ import annotations

import random
import re

import torch
from torch.nn import functional as F

HEADER = re.compile(r"<\|start\|>assistant to=(self|user)<\|message\|>")

# The KL anchor accepts the full assistant recipient grammar: to=self
# (reasoning), to=user (final answer), and to=<fn_name> tool-call recipients
# (the #15709 protocol catch — a call whose recipient is the function name
# was previously unmatched and dropped). The image-export gate above stays
# strict: an image response that routes to a tool is still refused.
KL_ANCHOR_HEADER = re.compile(
    r"<\|start\|>assistant to=(self|user|[A-Za-z_][A-Za-z0-9_.]*)<\|message\|>"
)


def validate(cfg: dict) -> None:
    if not isinstance(cfg, dict) or tuple(map(cfg.get, ("steps", "examples", "lr", "seed"))) != (8, 192, 1.5e-5, 4408):
        raise ValueError("route8 requires 8 steps on 192 examples, lr 1.5e-5, seed 4408")


def encode(processor, row: dict) -> tuple[list[int], tuple[int, int]]:
    if (not isinstance(row, dict) or set(row) != {"prompt", "reasoning", "answer"}
            or not all(isinstance(value, str) and value.strip() for value in row.values())):
        raise ValueError("route8 needs non-tool text only: prompt, reasoning, answer")
    text = processor.apply_chat_template([
        {"role": "user", "content": row["prompt"]},
        {"role": "assistant", "reasoning_content": row["reasoning"], "content": row["answer"]},
    ], tokenize=False, add_generation_prompt=False)
    headers = list(KL_ANCHOR_HEADER.finditer(text))
    # Reasoning first (to=self), then any delivery recipient: to=user or a
    # to=<fn_name> tool call. A second to=self is not a delivery and cannot
    # anchor the recipient distribution.
    if (
        len(headers) < 2
        or headers[0][1] != "self"
        or headers[1][1] == "self"
    ):
        raise ValueError(
            "expected Muse assistant headers to=self then a user/tool recipient"
        )
    tokens = processor.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    positions = []
    for header in headers:
        index = tokens.char_to_token(header.start(1))
        if index is None or index == 0 or tokens.offset_mapping[index][0] != header.start(1):
            raise ValueError("recipient does not begin at a token boundary")
        positions.append(index - 1)
    return tokens.input_ids[:positions[-1] + 2], (positions[0], positions[1])


def header_kl(parent, student):
    """Forward KL(parent || adapter), averaged over the two next-token distributions."""
    if parent.shape != student.shape or parent.shape[-2] != 2:
        raise ValueError("expected matching logits at two recipient positions")
    return F.kl_div(student.float().log_softmax(-1), parent.detach().float().log_softmax(-1),
                    log_target=True, reduction="none").sum(-1).mean()


def calibrate(model, examples, cfg: dict) -> list[float]:
    """Accumulate 24 unpadded examples per step, materializing only two vocab rows per forward."""
    validate(cfg)
    if len(examples) != cfg["examples"]:
        raise ValueError("route8 requires exactly 192 text examples")
    if any(not 0 <= a < b < len(ids) - 1 for ids, (a, b) in examples):
        raise ValueError("invalid next-token positions")
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if not trainable or any(not re.search(r"(?:^|\.)lora_[AB]\.", name) or ".vision_" in name
                            for name in trainable):
        raise ValueError("route8 requires an unmerged text LoRA with a frozen parent and vision tower")
    model.eval()
    device = next(iter(trainable.values())).device
    optimizer = torch.optim.AdamW(trainable.values(), lr=cfg["lr"])
    batch = len(examples) // cfg["steps"]
    order = random.Random(cfg["seed"]).sample(range(len(examples)), len(examples))
    losses = []
    for start in range(0, len(order), batch):
        optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for index in order[start:start + batch]:
            ids, positions = examples[index]
            inputs = dict(input_ids=torch.tensor([ids], device=device), use_cache=False,
                          logits_to_keep=torch.tensor(positions, device=device))
            with torch.no_grad(), model.disable_adapter():
                parent = model(**inputs).logits
            loss = header_kl(parent, model(**inputs).logits) / batch
            loss.backward()
            total += loss.detach()
        if not torch.isfinite(total):
            raise ValueError("non-finite route8 KL")
        optimizer.step()
        losses.append(total.item())
    optimizer.zero_grad(set_to_none=True)
    return losses


def check_headers(continuations: list[str]) -> list[str]:
    matches = [HEADER.match("<|start|>assistant" + text) for text in continuations]
    if len(matches) != 3 or not all(matches):
        raise ValueError("expected three valid image response headers; refusing export")
    return [match[1] for match in matches]


@torch.no_grad()
def image_routes(model, processor, images):
    from PIL import Image

    continuations = []
    for path in images:
        with Image.open(path) as image:
            messages = [{"role": "user", "content": [
                {"type": "image", "image": image.convert("RGB")},
                {"type": "text", "text": "Describe this image."},
            ]}]
            inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                   return_dict=True, return_tensors="pt").to(model.device)
        if "pixel_values" not in inputs or not inputs.pixel_values.numel():
            raise ValueError("image probe did not include pixels")
        output = model.generate(**inputs, do_sample=False, max_new_tokens=8)
        tail = output[0, inputs.input_ids.shape[1]:]
        continuations.append(processor.tokenizer.decode(tail, skip_special_tokens=False))
    return check_headers(continuations)


def run(cfg, base, adapter, rows, images, out):
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    validate(cfg)
    if out.exists() or len({path.resolve(strict=True) for path in images}) != 3:
        raise ValueError("use a new output directory and three distinct held-out images")
    processor = AutoProcessor.from_pretrained(base, local_files_only=True)
    examples = [encode(processor, row) for row in rows]
    parent = AutoModelForImageTextToText.from_pretrained(base, local_files_only=True, dtype="auto",
                                                        device_map={"": "cuda" if torch.cuda.is_available() else "cpu"})
    if parent.config.model_type != "muse_glimmer":
        raise ValueError("route8 requires the original Muse-Glimmer parent")
    model = PeftModel.from_pretrained(parent, adapter, is_trainable=True, local_files_only=True)
    losses = calibrate(model, examples, cfg)
    routes = image_routes(model, processor, images)
    model.save_pretrained(out)
    return {"ok": True, "recipient_kl": losses, "image_routes": routes, "out": str(out)}
