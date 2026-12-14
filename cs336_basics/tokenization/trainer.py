import os
import multiprocessing as mp

import tqdm
import regex as re

from dataclasses import dataclass
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import pairwise
from typing import BinaryIO, Optional, Tuple, List, Dict, Iterable

PATTERN_SPLIT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


def pre_tokenize_bytes(
    data: bytes,
    token_end_of_text: bytes,
    pattern_split: re.Pattern,
) -> Iterable[List[Tuple[bytes, ...]]]:
    for document_bytes in data.split(token_end_of_text):
        if not document_bytes:
            continue

        document_pre_tokens = []
        document_text = document_bytes.decode("utf-8")

        for match in pattern_split.finditer(document_text):
            token_bytes = tuple(bytes([byte]) for byte in match.group().encode("utf-8"))
            document_pre_tokens.append(token_bytes)

        yield document_pre_tokens


def pre_tokenize_chunk(
    input_path: str,
    bytes_range: Tuple[int, int],
    token_end_of_text: bytes,
    pattern_split: re.Pattern,
) -> Counter[Tuple[bytes, ...]]:
    counter = Counter()
    start_pos, end_pos = bytes_range

    with open(input_path, "rb") as binary_io:
        binary_io.seek(start_pos)
        batch_bytes = binary_io.read(end_pos - start_pos)

    for document_tokens in pre_tokenize_bytes(batch_bytes, token_end_of_text, pattern_split):
        for token_bytes in document_tokens:
            counter[token_bytes] += 1

    return counter


def build_frequencies_table(
    input_path: str,
    token_end_of_text: str,
    pattern_split: re.Pattern,
    desired_num_chunks: Optional[int] = None,
    verbose: bool = False,
) -> Dict[Tuple[bytes, ...], int]:
    if not token_end_of_text:
        raise ValueError("token_end_of_text cannot be empty")

    if desired_num_chunks is not None and desired_num_chunks <= 0:
        raise ValueError("workers_num must be positive")

    result = Counter()
    token_end_of_text = token_end_of_text.encode("utf-8")

    with open(input_path, "rb") as binary_io:
        batch_boundaries = find_chunk_boundaries(binary_io, desired_num_chunks, token_end_of_text)
        batch_boundaries_num = len(batch_boundaries)

    with ProcessPoolExecutor(max_workers=batch_boundaries_num, mp_context=mp.get_context("spawn")) as executor:
        futures = set()

        for start_pos, end_pos in pairwise(batch_boundaries):
            futures.add(
                executor.submit(
                    pre_tokenize_chunk,
                    input_path=input_path,
                    bytes_range=(start_pos, end_pos),
                    token_end_of_text=token_end_of_text,
                    pattern_split=pattern_split,
                )
            )

        futures_iterator = as_completed(futures)

        if verbose:
            futures_iterator = tqdm.tqdm(futures_iterator, total=len(futures))

        for future in futures_iterator:
            future_counter = future.result()
            result.update(future_counter)

    return result


def init_vocab(special_tokens: List[str]) -> Dict[int, bytes]:
    result: Dict[int, bytes] = {}

    for special_token in special_tokens:
        result[len(result)] = special_token.encode("utf-8")

    for idx in range(0, 255 + 1):
        result[len(result)] = bytes([idx])

    assert len(result) == len(special_tokens) + 256
    return result


def get_collation_to_merge(frequencies_table: Dict[Tuple[bytes, ...], int]) -> Optional[Tuple[bytes, ...]]:
    collocation_table: Dict[Tuple[bytes, ...], int] = {}

    for key, value in frequencies_table.items():
        for collocation_bytes in pairwise(key):
            if collocation_bytes not in collocation_table:
                collocation_table[collocation_bytes] = value
            else:
                collocation_table[collocation_bytes] += value

    if len(collocation_table) == 0:
        return None

    highest_frequency_value = max(collocation_table.values())

    highest_frequency_candidates = [
        collocation_bytes
        for collocation_bytes, frequency in collocation_table.items()
        if frequency == highest_frequency_value
    ]

    # Pick the lexicographically greater one
    result = sorted(highest_frequency_candidates)[-1]
    assert len(result) == 2 and all(type(item) is bytes for item in result)

    return result


def contains_collation(
    source: Tuple[bytes, ...],
    collation_prefix: bytes,
    collation_suffix: bytes,
) -> bool:
    for first, second in pairwise(source):
        if first == collation_prefix and second == collation_suffix:
            return True

    return False


def merge_all_collations(
    source: Tuple[bytes, ...],
    collation_prefix: bytes,
    collation_suffix: bytes,
) -> Tuple[bytes, ...]:
    result = []

    idx = 0
    while idx < len(source) - 1:
        key_current_token, key_next_token = source[idx], source[idx + 1]

        if key_current_token == collation_prefix and key_next_token == collation_suffix:
            result.append(collation_prefix + collation_suffix)
            idx += 2
        else:
            result.append(key_current_token)
            idx += 1

    assert idx <= len(source)

    if idx != len(source):
        result.extend(source[idx:])

    result = tuple(result)
    assert b"".join(result) == b"".join(source)

    return result


@dataclass(frozen=True)
class BPETokenizerFitResult:
    vocab: Dict[int, bytes]
    merges: List[Tuple[bytes, bytes]]
    special_tokens: List[str]
    iterations_num: int

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)


def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: List[str],
    pattern_split: re.Pattern = PATTERN_SPLIT,
    desired_num_chunks: Optional[int] = None,
    verbose: bool = False,
    verbose_iters_num: int = 1,
) -> BPETokenizerFitResult:
    # TODO: support multiple!
    assert len(special_tokens) == 1
    token_end_of_text = special_tokens[0]

    vocab = init_vocab([token_end_of_text])
    merges: List[Tuple[bytes, bytes]] = []

    frequencies_table = build_frequencies_table(
        input_path=input_path,
        token_end_of_text=token_end_of_text,
        pattern_split=pattern_split,
        desired_num_chunks=desired_num_chunks or mp.cpu_count(),
        verbose=verbose,
    )

    if verbose:
        print(f"Frequencies table is built, size: {len(frequencies_table)}")

    iterations_num = 0

    while len(vocab) < vocab_size and (collation_to_merge := get_collation_to_merge(frequencies_table)) is not None:
        collation_prefix, collation_suffix = collation_to_merge

        items_to_update = {}
        for item in frequencies_table.keys():
            if contains_collation(item, collation_prefix, collation_suffix):
                item_updated = merge_all_collations(item, collation_prefix, collation_suffix)

                assert item not in items_to_update
                assert item_updated not in frequencies_table
                items_to_update[item] = item_updated

        assert len(items_to_update) > 0

        for item, item_updated in items_to_update.items():
            frequencies_table[item_updated] = frequencies_table.pop(item)

        merges.append((collation_prefix, collation_suffix))
        vocab[len(vocab)] = collation_prefix + collation_suffix

        if verbose and iterations_num % verbose_iters_num == 0:
            print(f"Merging iteration {iterations_num} is complete, vocab: {len(vocab)}, merges: {len(merges)}")

        iterations_num += 1

    return BPETokenizerFitResult(
        vocab=vocab,
        merges=merges,
        special_tokens=special_tokens,
        iterations_num=iterations_num,
    )


if __name__ == "__main__":
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile("w") as input_file:
        input_file.write("low low low low low lower lower widest widest widest newest newest newest newest newest newest")
        input_file.flush()

        fit_result = train_bpe(
            input_path=input_file.name,
            vocab_size=1000,
            special_tokens=["<|endoftext|>"],
            pattern_split=re.compile("\\w+"),
            desired_num_chunks=1,
        )

        print(fit_result)
