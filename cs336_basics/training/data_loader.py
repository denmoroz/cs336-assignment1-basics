import numpy as np
import numpy.typing as npt
import torch

from typing import Iterator, Tuple
from jaxtyping import UInt32


def get_tokens_batch(
    dataset: npt.NDArray,
    batch_size: int,
    context_length: int,
    device: str,
    dtype: np.dtype = np.int64,
) -> tuple[UInt32[torch.Tensor, "b t"], UInt32[torch.Tensor, "b t"]]:
    assert dataset.ndim == 1
    assert np.issubdtype(dataset.dtype, np.integer)
    assert batch_size > 0
    assert context_length > 0
    assert len(dataset) >= context_length + 1

    # Random starting positions for each sequence
    starts = np.random.randint(low=0, high=len(dataset) - context_length, size=batch_size)
    offsets = np.arange(context_length)
    input_indices = starts[:, None] + offsets[None, :]

    input_tokens = dataset[input_indices]
    input_tokens = input_tokens.astype(dtype, copy=False)

    output_tokens = dataset[input_indices + 1]
    output_tokens = output_tokens.astype(dtype, copy=False)

    return (
        torch.from_numpy(input_tokens).to(device),
        torch.from_numpy(output_tokens).to(device),
    )


def iter_tokens_batches_with_no_context_overlaps(
    dataset: npt.NDArray,
    batch_size: int,
    context_length: int,
    device: str,
    dtype: np.dtype = np.int64,
) -> Iterator[Tuple[UInt32[torch.Tensor, "b t"], UInt32[torch.Tensor, "b t"]]]:
    assert dataset.ndim == 1
    assert np.issubdtype(dataset.dtype, np.integer)
    assert batch_size > 0
    assert context_length > 0
    assert len(dataset) >= context_length + 1

    tokens_per_batch = batch_size * context_length
    num_batches = (len(dataset) - 1) // tokens_per_batch
    num_tokens = num_batches * tokens_per_batch

    for start in range(0, num_tokens, tokens_per_batch):
        end = min(start + tokens_per_batch, num_tokens)

        input_tokens = dataset[start:end].reshape(-1, context_length)
        input_tokens = input_tokens.astype(dtype, copy=False)

        output_tokens = dataset[start + 1:end + 1].reshape(-1, context_length)
        output_tokens = output_tokens.astype(dtype, copy=False)

        assert input_tokens.shape == output_tokens.shape == (batch_size, context_length)

        yield (
            torch.from_numpy(input_tokens).to(device),
            torch.from_numpy(output_tokens).to(device),
        )
