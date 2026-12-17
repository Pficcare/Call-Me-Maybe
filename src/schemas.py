"""Pydantic models of the input and output data."""

import json

from pydantic import BaseModel, ConfigDict, Field

ArgumentValue = float | int | str | bool


class ParameterSpec(BaseModel):
    """Type of one function parameter, and its allowed values if any."""

    type: str
    enum: list[ArgumentValue] | None = Field(default=None, min_length=1)


def enum_choices(spec: ParameterSpec) -> list[str]:
    """Write the allowed values of a parameter as the text to generate.

    A string is kept as it is (the quotes are written by the program),
    any other value is written as JSON: 1 -> '1', True -> 'true'.

    Args:
        spec: A parameter that has allowed values.

    Returns:
        The allowed values as text, in file order.
    """
    choices: list[str] = []
    if spec.enum is None:
        return choices
    for value in spec.enum:
        if spec.type == "string":
            choices.append(str(value))
        else:
            choices.append(json.dumps(value))
    return choices


class ReturnSpec(BaseModel):
    """Return type of a function. It has no effect on the generation."""

    type: str


class FunctionDefinition(BaseModel):
    """One callable function, as described in functions_definition.json."""

    name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    description: str
    parameters: dict[str, ParameterSpec]
    returns: ReturnSpec


class PromptRequest(BaseModel):
    """One natural language request, from function_calling_tests.json."""

    prompt: str


class FunctionCall(BaseModel):
    """One entry of the output file. Extra keys are forbidden."""

    model_config = ConfigDict(extra="forbid")

    prompt: str
    name: str
    parameters: dict[str, ArgumentValue]
