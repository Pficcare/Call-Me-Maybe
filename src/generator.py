"""Turn each prompt into a function call."""

import json
import math
import sys
from typing import TYPE_CHECKING

from src.llm import encode_text
from src.schemas import (
    ArgumentValue,
    FunctionCall,
    FunctionDefinition,
    PromptRequest,
    enum_choices,
)
from src.prompts import build_arguments_prompt, build_selection_prompt
from src.decoder import generate_choice, generate_value
from src.rules import remove_leading_zeros

if TYPE_CHECKING:
    from llm_sdk import Small_LLM_Model


def process_prompts(
    model: "Small_LLM_Model",
    vocab: dict[int, str],
    prompts: list[PromptRequest],
    functions: list[FunctionDefinition],
) -> list[FunctionCall]:
    """Find the function call of every prompt.

    A prompt that fails is reported on stderr and left out of the
    result.

    Args:
        model: The language model.
        vocab: Token id -> decoded text.
        prompts: Requests to process.
        functions: Functions that can be called.

    Returns:
        One function call per successful prompt, in input order.
    """
    calls: list[FunctionCall] = []

    for prompt in prompts:
        print(f"\nPrompt: {prompt.prompt!r}")  # !r ca donne ""
        try:
            function = select_function(prompt, functions, model, vocab)
            print(f"  -> {function.name}")
            arguments = extract_arguments(prompt, function, model, vocab)
            call = build_call(prompt, function, arguments)
            print(f"  -> {call.parameters}")
            calls.append(call)
        except (ValueError, RuntimeError) as error:
            print(f"  -> Error: {error}", file=sys.stderr)

    failed = len(prompts) - len(calls)
    if failed > 0:
        print(f"{failed} of {len(prompts)} prompts failed", file=sys.stderr)

    return calls


def select_function(
    request: PromptRequest,
    functions: list[FunctionDefinition],
    model: "Small_LLM_Model",
    vocab: dict[int, str],
) -> FunctionDefinition:
    """Let the model choose the function that answers the request.

    Args:
        request: The natural language request.
        functions: Functions that can be called.
        model: The language model.
        vocab: Token id -> decoded text.

    Returns:
        The definition of the chosen function.

    Raises:
        RuntimeError: If no token is allowed or the name is unknown.
    """
    prompt = build_selection_prompt(request, functions)

    ids = encode_text(model, prompt)

    names: list[str] = []
    for el in functions:
        names.append(el.name)

    selected_name = generate_choice(model, vocab, ids, names)

    for function in functions:
        if function.name == selected_name:
            return function

    raise RuntimeError(f"Unknown function: {selected_name}")


def extract_arguments(
    request: PromptRequest,
    function: FunctionDefinition,
    model: "Small_LLM_Model",
    vocab: dict[int, str],
) -> str:
    """Generate the arguments of the function as a JSON object.

    The program writes the keys, the quotes and the punctuation; the
    model only generates the values, one parameter at a time. A
    parameter with allowed values (enum) is generated as a choice.

    Args:
        request: The natural language request.
        function: The chosen function.
        model: The language model.
        vocab: Token id -> decoded text.

    Returns:
        The JSON object as text, for example '{"a":2,"b":3}'.

    Raises:
        RuntimeError: If a value cannot be generated.
        ValueError: If a parameter type is not supported.
    """
    if not function.parameters:
        return "{}"

    prompt = build_arguments_prompt(request, function)
    arguments = ""
    remaining = len(function.parameters)

    for name, spec in function.parameters.items():
        remaining -= 1
        if remaining == 0:
            terminator = "}"
        else:
            terminator = ","

        quote = ""
        if spec.type == "string":
            quote = '"'

        arguments += json.dumps(name) + ":" + quote
        ids = encode_text(model, prompt + arguments)
        if spec.enum is not None:
            value = generate_choice(model, vocab, ids, enum_choices(spec))
        else:
            value = generate_value(model, vocab, ids, spec.type)
        if spec.type in ("number", "integer"):
            value = remove_leading_zeros(value)
        arguments += value + quote + terminator

    return "{" + arguments


def build_call(
    request: PromptRequest, function: FunctionDefinition, arguments: str
) -> FunctionCall:
    """Build the output entry from the generated arguments.

    Number parameters are converted to float, so 2 becomes 2.0.

    Args:
        request: The natural language request.
        function: The chosen function.
        arguments: JSON object text returned by extract_arguments.

    Returns:
        The function call.

    Raises:
        ValueError: If the arguments are not valid JSON, or if a
            number is too large or not finite.
    """
    parameters: dict[str, ArgumentValue] = json.loads(arguments)

    for name, spec in function.parameters.items():
        if spec.type == "number":
            try:
                number = float(parameters[name])
            except OverflowError as error:
                raise ValueError(f"Number too large for '{name}'") from error
            if not math.isfinite(number):
                raise ValueError(f"Number too large for '{name}'")
            parameters[name] = number

    return FunctionCall(
        prompt=request.prompt, name=function.name, parameters=parameters
    )
