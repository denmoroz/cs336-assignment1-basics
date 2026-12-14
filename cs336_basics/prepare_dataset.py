import typer
import pickle
import numpy as np

from itertools import islice
from multiprocessing import cpu_count
from pathlib import Path

from cs336_basics.tokenization.trainer import train_bpe
from cs336_basics.tokenization.tokenizer import Tokenizer
from cs336_basics.tokenization.utils import iterate_documents

app = typer.Typer()


@app.command()
def fit_and_save_tokenizer(
    input_path: str = "../data/TinyStoriesV2-GPT4-train.txt",
    output_path: str = "../data/TinyStoriesV2-GPT4-tokenizer.pkl",
    vocab_size: int = 10000,
    end_of_text_token: str = "<|endoftext|>",
    chunks_per_process: int = 8,
    verbose: bool = True,
    verbose_iters_num: int = 50,
) -> None:
    input_path = Path(input_path).resolve()
    print(f"Input path: {input_path}")

    output_path = Path(output_path).resolve()
    print(f"Output path: {output_path}")

    fit_result = train_bpe(
        input_path=input_path.as_posix(),
        vocab_size=vocab_size,
        special_tokens=[end_of_text_token],
        desired_num_chunks=cpu_count() * chunks_per_process,
        verbose=verbose,
        verbose_iters_num=verbose_iters_num,
    )
    print(f"Finished training {fit_result.vocab_size} sized tokenizer in {fit_result.iterations_num} iterations")

    tokenizer = Tokenizer.from_fit_result(fit_result)
    print(f"Built tokenizer, special tokens: {tokenizer.special_tokens} ({tokenizer.special_tokens_indices})")

    with output_path.open("wb") as out_file:
        pickle.dump(tokenizer, out_file)

    print(f"Saved tokenizer to {output_path}")


@app.command()
def tokenize_text(
    input_path: str,
    tokenizer_path: str = "../data/TinyStoriesV2-GPT4-tokenizer.pkl",
    write_tokens_per_chunk_num: int = 1_000_000,
    write_tokens_dtype: str = "uint32",
    verbose: bool = True,
    verbose_chunks_num: int = 1,
) -> None:
    assert write_tokens_per_chunk_num > 0
    assert verbose_chunks_num > 0

    dtype = np.dtype(write_tokens_dtype)
    assert np.issubdtype(dtype, np.integer)

    input_path = Path(input_path).resolve()
    print(f"Input path: {input_path}")
    assert input_path.exists() and input_path.is_file()

    output_path = input_path.with_suffix(".bin")
    print(f"Output path: {output_path}, dtype: {dtype}")

    tokenizer_path = Path(tokenizer_path).resolve()
    print(f"Tokenizer path: {tokenizer_path}")
    assert tokenizer_path.exists() and tokenizer_path.is_file()

    with tokenizer_path.open("rb") as tokenizer_file:
        tokenizer = pickle.load(tokenizer_file)
        assert isinstance(tokenizer, Tokenizer)

    print(f"Tokenizer loaded from {tokenizer_path}")
    special_tokens_indices = np.asarray(tokenizer.special_tokens_indices, dtype=dtype)
    assert min(tokenizer.vocab) >= 0
    assert max(tokenizer.vocab) <= np.iinfo(dtype).max

    input_documents_iterator = iterate_documents(input_path, tokenizer.special_tokens)
    output_tokens_iterator = tokenizer.encode_iterable(input_documents_iterator)

    tokens_total_num = 0
    tokens_special_num = 0
    chunks_num = 0

    with output_path.open("wb") as output_file:
        while True:
            tokens_chunk = np.fromiter(
                islice(output_tokens_iterator, write_tokens_per_chunk_num),
                dtype=dtype,
            )

            if tokens_chunk.size == 0:
                break

            tokens_chunk.tofile(output_file)

            tokens_total_num += tokens_chunk.size
            tokens_special_num += int(np.isin(tokens_chunk, special_tokens_indices).sum())
            chunks_num += 1

            if verbose and chunks_num % verbose_chunks_num == 0:
                print(f"Flushed chunk {chunks_num}: tokens processed = {tokens_total_num} ({tokens_special_num} special)")

    print(f"Written {tokens_total_num} tokens ({tokens_special_num} special) to {output_path}")


if __name__ == "__main__":
    app()
