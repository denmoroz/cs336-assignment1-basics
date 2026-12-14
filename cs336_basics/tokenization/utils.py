from pathlib import Path
from typing import Iterator, List


def iterate_documents(
    input_path: Path,
    special_tokens: List[str],
    read_chunk_size: int = 1024 * 1024,
) -> Iterator[str]:
    assert special_tokens
    assert read_chunk_size > 0

    # TODO: support multiple in future
    assert len(special_tokens) == 1
    special_token = special_tokens[0]

    buffer = ""

    with input_path.open(mode="r", encoding="utf-8", newline="") as file:
        while chunk := file.read(read_chunk_size):
            buffer += chunk

            documents = buffer.split(special_token)
            buffer = documents.pop()

            for document in documents:
                yield document + special_token

        if buffer:
            yield buffer
