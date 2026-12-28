"""Direct-answer prompts for Muse Glimmer (not reasoning or tool routing)."""


def direct_reply_prefix(prompt: str, *, full_text: str | None = None) -> str:
    """Put Muse's user recipient in the prompt, never in the graded answer.

    A bare assistant header leaves recipient selection to the model. Decoding
    with skip_special_tokens removes <|message|> but not the literal ' to=user'.
    For supervised examples only extend the mask when the rendered turn really
    starts with that recipient; keep other routes trainable.
    """
    if not prompt.endswith("<|start|>assistant"):
        return prompt
    direct = prompt + " to=user<|message|>"
    if full_text is not None and not full_text.startswith(direct):
        return prompt
    return direct


def render_direct_reply(tokenizer, messages) -> str:
    """Render a text-only, non-thinking evaluation request before tokenization."""
    options = {"tokenize": False, "add_generation_prompt": True}
    try:
        prompt = tokenizer.apply_chat_template(messages, enable_thinking=False, **options)
    except TypeError as exc:
        if "enable_thinking" not in str(exc):
            raise
        prompt = tokenizer.apply_chat_template(messages, **options)
    return direct_reply_prefix(prompt)
