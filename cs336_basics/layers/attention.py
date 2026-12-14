import math

import einops
import torch
import torch.nn as nn

from jaxtyping import Float, Int

from cs336_basics.layers.rope import RotaryPositionalEmbedding
from cs336_basics.layers.utils import scaled_dot_product_attention


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        rope: RotaryPositionalEmbedding | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()

        assert d_model > 0
        assert num_heads > 0
        assert d_model % num_heads == 0

        self.num_heads = num_heads
        self.d_model = d_model
        self.rope = rope

        # Q, K, V projections for all heads together
        self.proj_weights = nn.Parameter(torch.empty(3 * d_model, d_model, dtype=dtype, device=device))
        self.out_weights = nn.Parameter(torch.empty(d_model, d_model, dtype=dtype, device=device))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        sigma = math.sqrt(1.0 / self.d_model)

        for weights in (self.proj_weights, self.out_weights):
            nn.init.trunc_normal_(weights, mean=0.0, std=sigma, a=-3 * sigma, b=3 * sigma)

    def forward(
        self,
        x: Float[torch.Tensor, "... seq_len d_model"],
        token_positions: Int[torch.Tensor, "... seq_len"] | None = None,
    ) -> Float[torch.Tensor, "... seq_len d_model"]:
        seq_len = x.shape[-2]
        mask = torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device).tril_()

        x_proj = einops.einsum(x, self.proj_weights, "... d_model, proj_hidden d_model -> ... proj_hidden")

        q_heads, k_heads, v_heads = einops.rearrange(
            x_proj,
            "... seq_len (parts_num heads_num d_qkv) -> parts_num ... heads_num seq_len d_qkv",
            heads_num=self.num_heads,
            parts_num=3,
        )

        # Apply RoPE to queries and keys if positions given
        if token_positions is not None:
            assert self.rope is not None
            q_heads = self.rope(q_heads, token_positions)
            k_heads = self.rope(k_heads, token_positions)

        a_heads = scaled_dot_product_attention(
            q=q_heads,
            k=k_heads,
            v=v_heads,
            mask=mask,
        )

        a_heads = einops.rearrange(a_heads,"... heads_num seq_len d_qkv -> ... seq_len (heads_num d_qkv)")
        result = einops.einsum(a_heads, self.out_weights, "... d_in, d_out d_in -> ... d_out")

        return result
