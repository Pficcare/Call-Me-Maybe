"""Read the input JSON files and write the output file."""

import json
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from src.schemas import FunctionCall, FunctionDefinition, PromptRequest


def read_json(path: Path) -> object:  # Plus strict que Any : à valider
    """Read and parse a JSON file.

    Args:
        path: File to read.

    Returns:
        The parsed data, not validated yet.

    Raises:
        ValueError: If the file cannot be read, is not valid JSON, is
            nested too deeply or holds text that is not valid UTF-8.
    """
    try:
        with open(path, encoding="utf-8") as file:
            data: object = json.load(file)
        json.dumps(data, ensure_ascii=False).encode("utf-8")
        return data
    except OSError as error:
        raise ValueError(f"Cannot read '{path}': {error}") from error
    except (ValueError, RecursionError) as error:
        raise ValueError(f"Invalid JSON in '{path}': {error}") from error


def load_functions(path: Path) -> list[FunctionDefinition]:
    """Load and validate the function definitions.

    Args:
        path: The functions_definition JSON file.

    Returns:
        The function definitions, in file order.

    Raises:
        ValueError: If the file cannot be read, has an invalid format,
            is empty or defines the same name twice.
    """
    data = read_json(path)
    adapter = TypeAdapter(list[FunctionDefinition])
    try:
        functions = adapter.validate_python(data)
    except ValidationError as error:
        raise ValueError(f"Invalid format in '{path}': {error}") from error

    if not functions:
        raise ValueError(f"No function defined in '{path}'")

    seen: set[str] = set()
    for el in functions:
        if el.name in seen:
            raise ValueError(
                f"Duplicate function name in '{path}': {el.name}"
            )
        seen.add(el.name)
    return functions


def load_prompt(path: Path) -> list[PromptRequest]:
    """Load and validate the prompts.

    Args:
        path: The JSON file of prompts.

    Returns:
        The requests, in file order.

    Raises:
        ValueError: If the file cannot be read or has an invalid format.
    """
    data = read_json(path)
    adapter = TypeAdapter(list[PromptRequest])
    try:
        return adapter.validate_python(data)
    except ValidationError as error:
        raise ValueError(f"Invalid format in '{path}': {error}") from error


def check_output(path: Path) -> None:
    """Check that the output file can be written, before the model loads.

    The parent directories are created. A file created only for the
    check is removed; an existing file is left unchanged.

    Args:
        path: The output file.

    Raises:
        ValueError: If the file cannot be written.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        existed = path.exists()
        with open(path, "a", encoding="utf-8"):
            pass
        if not existed:
            path.unlink()
    except OSError as error:
        raise ValueError(f"Cannot write '{path}': {error}") from error


def results(path: Path, calls: list[FunctionCall]) -> None:
    """Write the function calls to the output file as JSON.

    The parent directories are created and an existing file is
    replaced.

    Args:
        path: The output file.
        calls: Function calls to write.

    Raises:
        ValueError: If the file cannot be written or a value is not
            valid JSON (NaN, infinity).
    """
    data = [call.model_dump() for call in calls]
    try:
        text = json.dumps(data, indent=4, allow_nan=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            file.write(text)
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot write '{path}': {error}") from error
