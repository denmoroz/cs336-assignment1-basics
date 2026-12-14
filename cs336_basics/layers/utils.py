import math

import einops
import torch

from jaxtyping import Float, Bool


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    y = x - x.max(dim=dim, keepdim=True)[0]
    y_exp = y.exp_()
    result = y_exp / y_exp.sum(dim=dim, keepdim=True)
    assert result.shape == x.shape
    return result


def scaled_dot_product_attention(
    q: Float[torch.Tensor, " ... queries d_k"],
    k: Float[torch.Tensor, " ... keys d_k"],
    v: Float[torch.Tensor, " ... keys d_v"],
    mask: Bool[torch.Tensor, " ... queries keys"] | None = None,
) -> Float[torch.Tensor, " ... queries d_v"]:
    d_k = q.shape[-1]

    s = einops.einsum(q, k, "... q_num d_k, ... k_num d_k -> ... q_num k_num")
    s /= math.sqrt(d_k)

    if mask is not None:
        # True allows (i, j) pair to attend
        s.masked_fill_(~mask, -torch.inf)

    return einops.einsum(softmax(s, dim=-1), v, "... q_num k_num, ... k_num d_v -> ... q_num d_v")


def get_token_positions_for(x: torch.Tensor) -> torch.Tensor:
    batch_size, seq_len = x.shape[0], x.shape[1]
    return torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, -1)
