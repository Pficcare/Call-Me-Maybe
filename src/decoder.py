"""Constrained decoding of a choice or a value, token by token."""

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from src.llm import get_next_logits
from src.rules import (
    is_choice_prefix,
    is_value_complete,
    is_value_end,
    is_value_prefix,
)

if TYPE_CHECKING:
    from llm_sdk import Small_LLM_Model


def apply_mask(
    logits: npt.NDArray[np.float64], allowed_ids: list[int]
) -> npt.NDArray[np.float64]:
    """Keep only the scores of the allowed tokens.

    Args:
        logits: Score of every token of the vocabulary.
        allowed_ids: Ids of the allowed tokens.

    Returns:
        A copy of logits where every other token is set to -inf.
    """
    masked = np.full_like(logits, -np.inf)
    masked[allowed_ids] = logits[allowed_ids]
    return masked


def select_token(masked_logits: npt.NDArray[np.float64]) -> int:
    """Pick the token with the best score (greedy).

    Args:
        masked_logits: Scores returned by apply_mask.

    Returns:
        The id of the best token.

    Raises:
        RuntimeError: If every token is masked.
    """
    if np.isneginf(masked_logits).all():
        raise RuntimeError("No allowed token")
    return int(np.argmax(masked_logits))


def find_choice_tokens(
    current: str, vocab: dict[int, str], choices: list[str]
) -> list[int]:
    """List the tokens that keep the text on the way to a choice.

    A token that starts with '"' ends the name: it is allowed only
    when current is already a full choice.

    Args:
        current: Name generated so far.
        vocab: Token id -> decoded text.
        choices: Names that can still be generated.

    Returns:
        The ids of the allowed tokens.
    """
    allowed: list[int] = []
    can_stop = current in choices
    for token_id, text in vocab.items():
        if is_value_end(text, "string"):
            if can_stop:
                allowed.append(token_id)
        elif text and is_choice_prefix(current + text, choices):
            allowed.append(token_id)
    return allowed


def find_matching_choices(current: str, choices: list[str]) -> list[str]:
    """Keep the choices that start with the generated text.

    Args:
        current: Name generated so far.
        choices: Possible names.

    Returns:
        The matching choices, in the same order.
    """
    matching: list[str] = []
    for choice in choices:
        if choice.startswith(current):
            matching.append(choice)
    return matching


def generate_choice(
    model: "Small_LLM_Model",
    vocab: dict[int, str],
    ids: list[int],
    choices: list[str],
) -> str:
    """Generate one of the choices with constrained decoding.

    The model is called until one choice is left or until it picks a
    token that ends the name. With a single choice, the model is not
    called at all.

    Args:
        model: The language model.
        vocab: Token id -> decoded text.
        ids: Token ids of the prompt. Generated tokens are appended.
        choices: Possible names.

    Returns:
        The chosen name.

    Raises:
        RuntimeError: If no token is allowed.
    """
    current = ""
    remaining = choices
    while len(remaining) > 1:
        logits = get_next_logits(model, ids)
        allowed = find_choice_tokens(current, vocab, remaining)
        token_id = select_token(apply_mask(logits, allowed))
        if is_value_end(vocab[token_id], "string"):
            return current
        ids.append(token_id)
        current += vocab[token_id]
        remaining = find_matching_choices(current, remaining)
    return remaining[0]


def find_value_tokens(
    current: str, vocab: dict[int, str], param_type: str
) -> list[int]:
    """List the tokens allowed after the value generated so far.

    A token that ends the value (see is_value_end) is allowed only
    when the value is complete. Any other token is allowed if the
    value stays a valid beginning of its type.

    Args:
        current: Value generated so far.
        vocab: Token id -> decoded text.
        param_type: "number", "integer", "boolean" or "string".

    Returns:
        The ids of the allowed tokens.

    Raises:
        ValueError: If param_type is not supported.
    """
    allowed: list[int] = []
    can_stop = is_value_complete(current, param_type)
    for token_id, text in vocab.items():
        if is_value_end(text, param_type):
            if can_stop:
                allowed.append(token_id)
        elif text and is_value_prefix(current + text, param_type):
            allowed.append(token_id)
    return allowed


def generate_value(
    model: "Small_LLM_Model",
    vocab: dict[int, str],
    ids: list[int],
    param_type: str,
) -> str:
    """Generate the value of one argument with constrained decoding.

    The token that ends the value is thrown away: the caller writes
    the quotes and the punctuation itself.

    Args:
        model: The language model.
        vocab: Token id -> decoded text.
        ids: Token ids of the prompt. Generated tokens are appended.
        param_type: "number", "integer", "boolean" or "string".

    Returns:
        The value as text, without quotes.

    Raises:
        RuntimeError: If no token is allowed, or if the value is not
            finished after 100 tokens.
        ValueError: If param_type is not supported.
    """
    max_tokens = 100
    current = ""
    for _ in range(max_tokens):
        logits = get_next_logits(model, ids)
        allowed = find_value_tokens(current, vocab, param_type)
        token_id = select_token(apply_mask(logits, allowed))
        if is_value_end(vocab[token_id], param_type):
            return current
        ids.append(token_id)
        current += vocab[token_id]
    raise RuntimeError(
        f"Value not finished after {max_tokens} tokens: {current[:20]}..."
    )
