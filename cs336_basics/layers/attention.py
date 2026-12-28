import math

import einops
import torch
import torch.nn as nn

from jaxtyping import Float, Int

from cs336_basics.layers.rope import RotaryPositionalEmbedding
from cs336_basics.layers.utils import scaled_dot_product_attention


def _rearrange_heads_tensor(x: torch.Tensor, heads_num: int) -> torch.Tensor:
    assert x.ndim >= 2
    assert x.shape[-1] % heads_num == 0

    return einops.rearrange(
        x,
        "... seq_len (heads_num d_head) -> ... heads_num seq_len d_head",
        heads_num=heads_num,
    )


class KVCache(nn.Module):
    @classmethod
    def for_mha_module(
        cls,
        target: "MultiHeadSelfAttention",
        batch_size: int,
        max_seq_len: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> "KVCache":
        return cls(
            d_head_kv=target.d_head,
            num_heads_kv=target.num_heads_kv,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            dtype=dtype,
            device=device,
        )

    def __init__(
        self,
        d_head_kv: int,
        num_heads_kv: int,
        batch_size: int,
        max_seq_len: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()

        self.position = 0
        self.max_seq_len = max_seq_len

        self.register_buffer(
            name="cache",
            tensor=torch.full(
                # Preallocate for maximum context length upfront
                size=(2, batch_size, num_heads_kv, 1, max_seq_len, d_head_kv),
                # For debugging visibility
                fill_value=torch.nan,
                dtype=dtype,
                device=device,
                requires_grad=False,
            ),
            persistent=False,
        )

    @torch.no_grad()
    def extend(self, k: torch.Tensor, v: torch.Tensor) -> None:
        assert k.shape == v.shape
        seq_len = k.shape[-2]

        insert_start_pos, insert_end_pos = self.position, self.position + seq_len
        assert 0 <= insert_start_pos <= insert_end_pos <= self.max_seq_len

        k_dst = self.cache[0, ..., insert_start_pos:insert_end_pos, :]
        v_dst = self.cache[1, ..., insert_start_pos:insert_end_pos, :]
        assert k.shape == v.shape == k_dst.shape == v_dst.shape

        k_dst.copy_(k)
        v_dst.copy_(v)

        self.position = insert_end_pos

    @torch.no_grad()
    def get(self) -> tuple[torch.Tensor, torch.Tensor]:
        k_seq = self.cache[0, ..., :self.position, :]
        v_seq = self.cache[1, ..., :self.position, :]

        return k_seq, v_seq

    def reset(self) -> None:
        self.position = 0


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_heads_kv: int | None = None,
        rope: RotaryPositionalEmbedding | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()

        assert d_model > 0
        assert num_heads > 0
        assert d_model % num_heads == 0

        if num_heads_kv is None:
            num_heads_kv = num_heads

        assert 0 < num_heads_kv <= num_heads
        assert num_heads % num_heads_kv == 0

        self.num_heads = num_heads
        self.num_heads_kv = num_heads_kv
        self.d_model = d_model
        self.d_head = d_model // num_heads
        self.d_kv = self.d_head * num_heads_kv
        self.rope = rope

        # Q, K, V projections for all heads together
        self.proj_weights = nn.Parameter(torch.empty(d_model + 2 * self.d_kv, d_model, dtype=dtype, device=device))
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
        kv_cache: KVCache | None = None,
    ) -> Float[torch.Tensor, "... seq_len d_model"]:
        x_proj = einops.einsum(x, self.proj_weights, "... d_model, proj_hidden d_model -> ... proj_hidden")
        q, k, v = x_proj.split([self.d_model, self.d_kv, self.d_kv], dim=-1)

        # GQA: KV heads might be reused for Q heads
        q_heads = _rearrange_heads_tensor(q, heads_num=self.num_heads)
        k_heads = _rearrange_heads_tensor(k, heads_num=self.num_heads_kv)
        v_heads = _rearrange_heads_tensor(v, heads_num=self.num_heads_kv)

        # Apply RoPE to queries and keys if positions given
        if token_positions is not None:
            assert self.rope is not None
            q_heads = self.rope(q_heads, token_positions)
            k_heads = self.rope(k_heads, token_positions)

        q_heads = einops.rearrange(
            q_heads,
            "... (heads_kv_num groups_num) seq_len d_head -> ... heads_kv_num groups_num seq_len d_head",
            heads_kv_num=self.num_heads_kv,
        )

        k_heads = k_heads.unsqueeze(-3)
        v_heads = v_heads.unsqueeze(-3)

        # Use KV-cache if defined
        if kv_cache is not None:
            kv_cache.extend(k=k_heads, v=v_heads)
            k_heads, v_heads = kv_cache.get()

        # Build casual mask based on shapes of Q, K / V as they might be different (non-square):
        # square is in prefill, Q.seq_len = 1 in autoregressive inference with K / V seq_len growing with sequence
        # TODO: use SWA here instead?
        q_seq_len, kv_seq_len = q_heads.shape[-2], k_heads.shape[-2]
        diagonal_pos = kv_seq_len - q_seq_len
        mask = torch.ones((q_seq_len, kv_seq_len), dtype=torch.bool, device=x.device).tril_(diagonal=diagonal_pos)

        a_heads = scaled_dot_product_attention(
            q=q_heads,
            k=k_heads,
            v=v_heads,
            mask=mask,
        )

        a_heads = einops.rearrange(a_heads,"... heads_kv_num groups_num seq_len d_qkv -> ... seq_len (heads_kv_num groups_num d_qkv)")
        result = einops.einsum(a_heads, self.out_weights, "... d_in, d_out d_in -> ... d_out")

        return result
