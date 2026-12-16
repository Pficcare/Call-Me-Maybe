"""Small wrappers around llm_sdk."""

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from llm_sdk import Small_LLM_Model


# Reference differer Mpy/Python
def load_model(model_name: str) -> "Small_LLM_Model":
    """Load the language model.

    llm_sdk is imported only when this function is called.

    Args:
        model_name: Hugging Face name, for example "Qwen/Qwen3-0.6B".

    Returns:
        The loaded model.

    Raises:
        ValueError: If the model cannot be loaded.
    """
    from llm_sdk import Small_LLM_Model

    try:
        model = Small_LLM_Model(model_name)
    except OSError as error:
        raise ValueError(
            f"Cannot load model '{model_name}': {error}"
        ) from error
    return model


def get_vocab_path(model: "Small_LLM_Model") -> str:
    """Return the path of the vocabulary file of the model.

    Args:
        model: The language model.

    Returns:
        The path of vocab.json.

    Raises:
        ValueError: If the file cannot be found.
    """
    try:
        path: str = model.get_path_to_vocab_file()
    except OSError as error:
        raise ValueError(
            f"Cannot find the vocabulary file: {error}"
        ) from error
    return path


def encode_text(model: "Small_LLM_Model", text: str) -> list[int]:
    """Turn a text into token ids.

    Args:
        model: The language model.
        text: Text to encode.

    Returns:
        The token ids.
    """
    ids: list[int] = model.encode(text)[0].tolist()
    return ids


def get_next_logits(
    model: "Small_LLM_Model", ids: list[int]
) -> npt.NDArray[np.float64]:
    """Return the scores of the token that comes after ids.

    Args:
        model: The language model.
        ids: Token ids of the text so far.

    Returns:
        One score (logit) per token of the vocabulary.
    """
    logits = model.get_logits_from_input_ids(ids)
    return np.array(logits, dtype=np.float64)
