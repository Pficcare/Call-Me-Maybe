"""Build the prompts sent to the model."""

from src.schemas import FunctionDefinition, PromptRequest, enum_choices


def format_function(functions: list[FunctionDefinition]) -> str:
    """Describe the functions, one per line.

    Example of line:
        - fn_add_numbers(a: number, b: number): Add two numbers.

    A parameter with allowed values shows them:
        firmware: string (one of: v1.0, beta)

    Args:
        functions: Functions to describe.

    Returns:
        The description text.
    """
    lines: list[str] = []

    for function in functions:
        params: list[str] = []
        for name, spec in function.parameters.items():
            param = f"{name}: {spec.type}"
            if spec.enum is not None:
                param += f" (one of: {', '.join(enum_choices(spec))})"
            params.append(param)
        signature = f"{function.name}({', '.join(params)})"
        lines.append(f"- {signature}: {function.description}")

    return "\n".join(lines)


def build_chat_prompt(user: str, answer_start: str) -> str:
    """Wrap a user message in the Qwen chat format.

    The thinking block is left empty so that the model answers
    directly, and the answer of the model starts with answer_start.

    Args:
        user: Message of the user.
        answer_start: Beginning of the answer, written for the model.

    Returns:
        The full prompt.
    """
    return (
        f"<|im_start|>user\n{user}<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n"
        f"{answer_start}"
    )


def build_selection_prompt(
    request: PromptRequest, functions: list[FunctionDefinition]
) -> str:
    """Build the prompt that asks which function to call.

    The answer starts with '{"name": "', so the next tokens are the
    function name.

    Args:
        request: The natural language request.
        functions: Functions that can be called.

    Returns:
        The full prompt.
    """
    catalog = format_function(functions)

    user = (
        "Available functions:\n"
        f"{catalog}\n\n"
        f"Request: {request.prompt}\n"
        "Answer with the function call in JSON."
    )
    return build_chat_prompt(user, '{"name": "')


def build_arguments_prompt(
    request: PromptRequest, function: FunctionDefinition
) -> str:
    """Build the prompt that asks for the arguments of a function.

    The answer starts with '{'; extract_arguments then appends the
    keys and the values.

    Args:
        request: The natural language request.
        function: The chosen function.

    Returns:
        The full prompt.
    """
    signature = format_function([function])

    user = (
        "Function:\n"
        f"{signature}\n\n"
        f"Request: {request.prompt}\n"
        "Answer with the arguments in JSON."
    )
    return build_chat_prompt(user, "{")
