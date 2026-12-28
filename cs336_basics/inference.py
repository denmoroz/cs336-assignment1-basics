import typer
import pickle
import random
import numpy as np

import torch
from torch.distributions import Categorical

from pathlib import Path
from typing import List

from cs336_basics.tokenization.tokenizer import Tokenizer
from cs336_basics.layers.transformer import Transformer
from cs336_basics.layers.transformer import TransformerKVCache
from cs336_basics.layers.utils import softmax

app = typer.Typer()

def sample_next_token(next_token_logits: torch.Tensor, temperature: float, top_p: float) -> int:
    next_token_proba = softmax(next_token_logits / temperature, dim=0)
    assert next_token_proba.ndim == 1

    # Nucleus sampling
    if top_p != 1.0:
        sorted_proba, sorted_indices = torch.sort(next_token_proba, descending=True)
        cumulative_proba = torch.cumsum(sorted_proba, dim=0)

        # Select tokens with cum_p >= top_p but at least one token
        selector = torch.cat(
            [
                torch.ones_like(cumulative_proba[:1], dtype=torch.bool),
                cumulative_proba[:-1] < top_p,
            ]
        )

        # Zero out and renormalize
        next_token_proba[sorted_indices[~selector]] = 0.0
        next_token_proba /= next_token_proba.sum()

    next_token_distribution = Categorical(probs=next_token_proba)
    next_token_sample = int(next_token_distribution.sample().item())

    return next_token_sample


def complete_tokens(
    model: Transformer,
    input_tokens: List[int],
    end_of_text_token_idx: int,
    temperature: float,
    top_p: float,
    max_length: int,
    use_kv_cache: bool = False,
) -> List[int]:
    model.eval()

    result = input_tokens.copy()
    end_of_text_token_generated = False

    with torch.inference_mode():
        model_device = next(model.parameters()).device
        kv_cache = TransformerKVCache(model, batch_size=1) if use_kv_cache else None

        while not end_of_text_token_generated and len(result) < max_length:
            position = 0

            if kv_cache:
                if kv_cache.is_full:
                    kv_cache.reset()

                position = kv_cache.position

            # On prefill or cache reset we need to feed full context window of tokens to populate KV cache
            # Otherwise we can stream the next token and reuse KV cache of already stored tokens
            # TODO:
            #  in current implementation it only makes sense until context window is not full
            #  after that it will always reset and prefill cache with all context_length previous tokens again and again
            #  as a solution we can use Sliding Window Attention + Rolling KVCache of some fixed size (like Mistral 7B)
            #  then casual mask will be not triangular but window_size diagonal and KV cache can be rolled to the left
            #  as soon as needed - it will correspond to training procedure exactly then
            context_tokens = result[-model.context_length:] if position == 0 else [result[-1]]

            context_tokens_tensor = torch.tensor(context_tokens, dtype=torch.int64, device=model_device)
            context_tokens_tensor = context_tokens_tensor.unsqueeze(0)

            next_token_logits = model(context_tokens_tensor, kv_cache=kv_cache)[0, -1, :]
            next_token_sample = sample_next_token(next_token_logits, temperature, top_p)

            result.append(next_token_sample)
            end_of_text_token_generated = next_token_sample == end_of_text_token_idx

    return result


def complete_text(
    tokenizer: Tokenizer,
    model: Transformer,
    input_text: str,
    end_of_text_token: str,
    temperature: float,
    top_p: float,
    max_length: int,
) -> str:
    end_of_text_token_idx = tokenizer.special_tokens_map[end_of_text_token]
    assert 0 <= end_of_text_token_idx < len(tokenizer.vocab)

    input_tokens = tokenizer.encode(input_text) if input_text else []

    completed_tokens = complete_tokens(
        model=model,
        input_tokens=input_tokens,
        end_of_text_token_idx=end_of_text_token_idx,
        temperature=temperature,
        top_p=top_p,
        max_length=max_length,
    )

    return tokenizer.decode(completed_tokens)


@app.command()
def complete(
    model_checkpoint_path: str,
    input_text: str,
    context_length: int = 256,
    model_d: int = 512,
    model_d_ff: int = 1344,
    model_num_heads: int = 16,
    model_num_layers: int = 4,
    model_rope_theta: float = 10000,
    device: str = "mps:0",
    tokenizer_path: str = "../data/TinyStoriesV2-GPT4-tokenizer.pkl",
    end_of_text_token: str = "<|endoftext|>",
    temperature: float = 1.0,
    top_p: float = 1.0,
    max_length: int = 4096,
    random_seed: int = 42,
) -> None:
    print(f"Random seed: {random_seed}")
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)

    tokenizer_path = Path(tokenizer_path).resolve()
    print(f"Tokenizer path: {tokenizer_path}")
    assert tokenizer_path.exists() and tokenizer_path.is_file()

    with tokenizer_path.open("rb") as tokenizer_file:
        tokenizer = pickle.load(tokenizer_file)
        assert isinstance(tokenizer, Tokenizer)

    vocab_size = len(tokenizer.vocab)
    print(f"Vocab size: {vocab_size}")

    model = Transformer(
        vocab_size=vocab_size,
        d_model=model_d,
        num_heads=model_num_heads,
        d_ff=model_d_ff,
        rope_theta=model_rope_theta,
        context_length=context_length,
        num_layers=model_num_layers,
    )

    model = model.to(device)
    print(f"Model:\n{model}")

    model_checkpoint_path = Path(model_checkpoint_path).resolve()
    print(f"Model checkpoint path: {model_checkpoint_path}")
    assert model_checkpoint_path.exists() and model_checkpoint_path.is_file()

    with model_checkpoint_path.open("rb") as checkpoint_file:
        model.load_state_dict(
            state_dict={
                # In case of compiled model checkpoint
                key.replace("_orig_mod.", ""): tensor
                for key, tensor in torch.load(checkpoint_file)["model"].items()
            }
        )

    print(f"Loaded model state from {model_checkpoint_path}")

    print(f"Input text:\n{input_text}")

    completed_text = complete_text(
        tokenizer=tokenizer,
        model=model,
        input_text=input_text,
        end_of_text_token=end_of_text_token,
        temperature=temperature,
        top_p=top_p,
        max_length=max_length,
    )

    print(f"Completed text:\n{completed_text}")


if __name__ == "__main__":
    app()
