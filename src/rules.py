"""Rules that say if a text is a valid value, or the beginning of one."""

import re
from collections.abc import Sequence


def is_choice_prefix(text: str, choices: Sequence[str]) -> bool:
    """Tell if text is the beginning of at least one choice.

    Args:
        text: Text generated so far.
        choices: Possible names.

    Returns:
        True if one choice starts with text.
    """
    for choice in choices:
        if choice.startswith(text):
            return True
    return False


def is_number_complete(text: str) -> bool:
    """Tell if text is a complete number.

    Same grammar as a JSON number, except that leading zeros are
    accepted ('05'); remove_leading_zeros cleans them afterwards.

    Args:
        text: Text to check.

    Returns:
        True if text is a complete number.
    """
    pattern = r"-?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?"
    return re.fullmatch(pattern, text) is not None


def is_number_prefix(text: str) -> bool:
    """Tell if text can still become a number.

    It can if it is already complete, or if one more digit completes
    it ('1.' becomes '1.0').

    Args:
        text: Text to check.

    Returns:
        True if text is the beginning of a number.
    """
    return is_number_complete(text) or is_number_complete(text + "0")


def is_integer_complete(text: str) -> bool:
    """Tell if text is a complete integer: an optional '-' and digits.

    Args:
        text: Text to check.

    Returns:
        True if text is a complete integer.
    """
    pattern = r"-?[0-9]+"
    return re.fullmatch(pattern, text) is not None


def is_integer_prefix(text: str) -> bool:
    """Tell if text can still become an integer.

    Args:
        text: Text to check.

    Returns:
        True if text is the beginning of an integer.
    """
    return is_integer_complete(text) or is_integer_complete(text + "0")


def remove_leading_zeros(text: str) -> str:
    """Remove the leading zeros of a number, to get valid JSON.

    '05' becomes '5' and '-007.5' becomes '-7.5'; '0' and '0.5' stay
    the same.

    Args:
        text: A complete number or integer.

    Returns:
        The number without leading zeros.
    """
    return re.sub(r"^(-?)0+(?=[0-9])", r"\1", text)


def is_boolean_complete(text: str) -> bool:
    """Tell if text is 'true' or 'false'.

    Args:
        text: Text to check.

    Returns:
        True if text is a complete boolean.
    """
    return text == "true" or text == "false"


def is_boolean_prefix(text: str) -> bool:
    """Tell if text is the beginning of 'true' or 'false'.

    Args:
        text: Text to check.

    Returns:
        True if text can still become a boolean.
    """
    return "true".startswith(text) or "false".startswith(text)


def is_string_prefix(text: str) -> bool:
    """Tell if text can be part of a string value.

    Double quotes, backslashes and control characters are refused,
    so the value never needs a JSON escape.

    Args:
        text: Text to check.

    Returns:
        True if text is a valid string value.
    """
    pattern = r'[^"\\\x00-\x1f]*'
    return re.fullmatch(pattern, text) is not None


def is_value_prefix(text: str, param_type: str) -> bool:
    """Tell if text can still become a value of param_type.

    Args:
        text: Text to check.
        param_type: "number", "integer", "boolean" or "string".

    Returns:
        True if text is the beginning of a value.

    Raises:
        ValueError: If param_type is not supported.
    """
    if param_type == "number":
        return is_number_prefix(text)
    if param_type == "integer":
        return is_integer_prefix(text)
    if param_type == "boolean":
        return is_boolean_prefix(text)
    if param_type == "string":
        return is_string_prefix(text)
    raise ValueError(f"Unsupported parameter type: {param_type}")


def is_value_complete(text: str, param_type: str) -> bool:
    """Tell if text is a complete value of param_type.

    A string is complete as soon as it is valid, even when empty.

    Args:
        text: Text to check.
        param_type: "number", "integer", "boolean" or "string".

    Returns:
        True if text is a complete value.

    Raises:
        ValueError: If param_type is not supported.
    """
    if param_type == "number":
        return is_number_complete(text)
    if param_type == "integer":
        return is_integer_complete(text)
    if param_type == "boolean":
        return is_boolean_complete(text)
    if param_type == "string":
        return is_string_prefix(text)
    raise ValueError(f"Unsupported parameter type: {param_type}")


def is_value_end(text: str, param_type: str) -> bool:
    """Tell if a token ends a value of param_type.

    A number, integer or boolean ends with a token that starts with
    ',' or '}', a string with a token that starts with '"'. Tokens
    like '",' are accepted because the model prefers them.

    Args:
        text: Decoded text of the token.
        param_type: "number", "integer", "boolean" or "string".

    Returns:
        True if the token ends the value.

    Raises:
        ValueError: If param_type is not supported.
    """
    if param_type in ("number", "integer", "boolean"):
        return text.startswith(",") or text.startswith("}")
    if param_type == "string":
        return text.startswith('"')
    raise ValueError(f"Unsupported parameter type: {param_type}")
