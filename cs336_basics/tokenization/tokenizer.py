import pickle as pkl
import regex as re

from functools import lru_cache
from itertools import pairwise
from typing import List, Iterable, Iterator

from cs336_basics.tokenization.trainer import PATTERN_SPLIT
from cs336_basics.tokenization.trainer import BPETokenizerFitResult
from cs336_basics.tokenization.trainer import merge_all_collations


@lru_cache(maxsize=128)
def _get_special_tokens_pattern(
    special_tokens: tuple[str, ...],
) -> re.Pattern:
    return re.compile(
        "("
        + "|".join(
            re.escape(token)
            for token in sorted(special_tokens, key=len, reverse=True)
        )
        + ")"
    )


def split_text_into_documents(
    text: str,
    special_tokens: list[str] | None,
) -> Iterable[str]:
    if not special_tokens:
        yield text
        return

    pattern = _get_special_tokens_pattern(tuple(special_tokens))
    yield from (chunk for chunk in pattern.split(text) if chunk)


class Tokenizer(object):
    @classmethod
    def from_fit_result(cls, fit_result: BPETokenizerFitResult) -> "Tokenizer":
        return cls(
            vocab=fit_result.vocab,
            merges=fit_result.merges,
            special_tokens=fit_result.special_tokens,
        )

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str,
        merges_filepath: str,
        special_tokens: list[str] | None = None,
    ) -> "Tokenizer":
        with open(vocab_filepath, "rb") as vocab_file:
            vocab = pkl.load(vocab_file)

        with open(merges_filepath, "rb") as merge_file:
            merges = pkl.load(merge_file)

        return cls(
            vocab=vocab,
            merges=merges,
            special_tokens=special_tokens,
        )

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
        split_pattern: re.Pattern = PATTERN_SPLIT,
    ) -> None:
        self.vocab = vocab
        self.merges = merges
        self.split_pattern = split_pattern
        self.special_tokens = special_tokens or []

        self._init_runtime_state()

    def _init_runtime_state(self) -> None:
        self.vocab_inverse = {value: key for key, value in self.vocab.items()}
        self.merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}

        self.special_tokens_map = {token: self.vocab_inverse[token.encode("utf-8")] for token in self.special_tokens}
        self.special_tokens_indices = list(self.special_tokens_map.values())

    def __getstate__(self) -> dict:
        return {
            "vocab": self.vocab,
            "merges": self.merges,
            "split_pattern": self.split_pattern,
            "special_tokens": self.special_tokens,
        }

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._init_runtime_state()

    @lru_cache(maxsize=65_536)
    def _encode_pre_token(self, pre_token: str) -> tuple[int, ...]:
        token_bytes = tuple(bytes([byte]) for byte in pre_token.encode("utf-8"))

        while len(token_bytes) > 1:
            best_pair = None
            best_rank = len(self.merges)

            # Find the earliest applicable merge
            for pair in pairwise(token_bytes):
                rank = self.merge_ranks.get(pair)

                if rank is not None and rank < best_rank:
                    best_pair = pair
                    best_rank = rank

            if best_pair is None:
                break

            token_bytes = merge_all_collations(token_bytes, *best_pair)

        return tuple(self.vocab_inverse[token] for token in token_bytes)

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for text in iterable:
            for text_chunk in split_text_into_documents(text, self.special_tokens):
                if text_chunk in self.special_tokens_map:
                    yield self.special_tokens_map[text_chunk]
                else:
                    for match in self.split_pattern.finditer(text_chunk):
                        yield from self._encode_pre_token(match.group())

    def encode(self, text: str) -> List[int]:
        return list(self.encode_iterable([text]))

    def decode(self, ids: List[int]) -> str:
        return b"".join(self.vocab[idx] for idx in ids).decode("utf-8", errors="replace")
