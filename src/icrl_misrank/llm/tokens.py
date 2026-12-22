"""One tokenisation rule for scoring, SFT and GRPO.

Chat-template prompts already contain the model's special tokens, so they are encoded without additions.
Plain-text (base-style) prompts get only the *prefix* special tokens the tokenizer would add (a BOS for Llama,
Gemma, OLMo; nothing for Qwen) - never a suffix such as an EOS, which some tokenizers append and which would
put the scored position after an end-of-text token.

An option label after a prompt is ``separator + [label token]`` (``split_label``): usually one token with an
empty separator (``" A"``), but Qwen, Llama 3 and OLMo split a digit from its space (``" 1"`` ->
``[" ", "1"]``). Scoring (backends) and training (``tokenize_marked``) both use this one decomposition.
"""
from __future__ import annotations


def special_prefix(tokenizer) -> list[int]:
    cached = getattr(tokenizer, "_icrl_special_prefix", None)
    if cached is not None:
        return cached
    probe = "Step 1 of 6. Action:"
    with_sp = list(tokenizer(probe, add_special_tokens=True)["input_ids"])
    plain = list(tokenizer(probe, add_special_tokens=False)["input_ids"])
    prefix: list[int] = []
    for k in range(len(with_sp) - len(plain) + 1):
        if with_sp[k:k + len(plain)] == plain:
            prefix = with_sp[:k]
            break
    try:
        tokenizer._icrl_special_prefix = prefix
    except AttributeError:  # pragma: no cover - tokenizer without a __dict__
        pass
    return prefix


def encode(tokenizer, text: str, base_style: bool) -> list[int]:
    ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
    return (special_prefix(tokenizer) + ids) if base_style else ids


def split_label(prompt_ids: list[int], full_ids: list[int]) -> tuple[tuple[int, ...], int] | None:
    """``(separator ids, label id)`` when ``full_ids == prompt_ids + separator + [label id]``, else None.

    None means the label changes the tokenisation of the prompt itself (a merge across the boundary), so the
    prompt is not a prefix of prompt + label and the label cannot be read off the prompt's continuation.
    """
    n = len(prompt_ids)
    if len(full_ids) <= n or list(full_ids[:n]) != list(prompt_ids):
        return None
    return tuple(int(t) for t in full_ids[n:-1]), int(full_ids[-1])


def common_prefix(a: list[int], b: list[int]) -> int:
    """Length of the longest common prefix of two token lists."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n
