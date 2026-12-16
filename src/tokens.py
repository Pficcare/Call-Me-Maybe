"""Load the vocabulary of the model and decode its tokens."""

from pathlib import Path
from src.json_io import read_json
from pydantic import TypeAdapter, ValidationError


def byte_decoder() -> dict[str, int]:
    """Build the table from vocabulary characters to bytes.

    A byte-level BPE vocabulary writes every byte as a printable
    character: printable bytes keep their own character, the other
    bytes get the characters from 256 upward.

    Returns:
        Character -> byte value, for the 256 bytes.
    """
    print_b: set[int] = (
        set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    )
    decoder: dict[str, int] = {}

    for el in print_b:
        decoder[chr(el)] = el

    i = 0
    for el in range(256):
        if el not in print_b:
            decoder[chr(256 + i)] = el
            i += 1

    return decoder


def decode_token(token: str, byte_decoder: dict[str, int]) -> str | None:
    """Decode one vocabulary entry into real text.

    Args:
        token: Entry as written in vocab.json, for example 'Ġhello'.
        byte_decoder: Table returned by byte_decoder().

    Returns:
        The decoded text (' hello'), or None if the bytes are only a
        part of a UTF-8 character.

    Raises:
        ValueError: If token holds a character that is not in the table.
    """
    l_octet: list[int] = []

    for c in token:
        if c not in byte_decoder:
            raise ValueError(f"Unsupported character in the vocabulary: {c!r}")
        x = byte_decoder[c]
        l_octet.append(x)
    try:
        text = bytes(l_octet).decode("utf-8")
    except UnicodeDecodeError:
        return None
    return text


def load_vocabulary(path: str) -> dict[int, str]:
    """Load vocab.json and decode every token.

    Tokens that are not complete UTF-8 text are left out.

    Args:
        path: Path of vocab.json.

    Returns:
        Token id -> decoded text.

    Raises:
        ValueError: If the file cannot be read, is not a JSON object of
            token -> id, or holds an unknown character.
    """
    p = Path(path)

    jason = read_json(p)

    adapter = TypeAdapter(dict[str, int])
    try:
        datas: dict[str, int] = adapter.validate_python(jason)
    except ValidationError as error:
        raise ValueError(f"Invalid vocabulary format in '{path}'") from error

    decoder: dict[str, int] = byte_decoder()

    vocab: dict[int, str] = {}

    for el, id in datas.items():
        txt = decode_token(el, decoder)
        if txt is None:
            continue
        vocab[id] = txt
    return vocab
