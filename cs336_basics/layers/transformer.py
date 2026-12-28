import torch
import torch.nn as nn

from torch.utils.flop_counter import FlopCounterMode
from jaxtyping import Float, Int

from cs336_basics.layers.linear import Linear
from cs336_basics.layers.embedding import Embedding
from cs336_basics.layers.normalization import RMSNorm
from cs336_basics.layers.rope import RotaryPositionalEmbedding
from cs336_basics.layers.attention import MultiHeadSelfAttention
from cs336_basics.layers.attention import KVCache
from cs336_basics.layers.feed_forward_swiglu import SwiGLU
from cs336_basics.layers.utils import get_token_positions_for


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        rope: RotaryPositionalEmbedding,
    ) -> None:
        super().__init__()
        self.norm_1 = RMSNorm(d_model)
        self.mha = MultiHeadSelfAttention(d_model, num_heads, rope=rope)
        self.norm_2 = RMSNorm(d_model)
        self.swiglu = SwiGLU(d_model, d_ff)

    def reset_parameters(self) -> None:
        for module in (self.norm_1, self.mha, self.norm_2, self.swiglu):
            module.reset_parameters()

    def forward(
        self,
        x: Float[torch.Tensor, "batch seq_len d_model"],
        token_positions: Int[torch.Tensor, "batch seq_len"] | None = None,
        kv_cache: KVCache | None = None,
    ) -> Float[torch.Tensor, "batch seq_len d_model"]:
        if token_positions is None:
            token_positions = get_token_positions_for(x)

        x = x + self.mha(self.norm_1(x), token_positions, kv_cache=kv_cache)
        x = x + self.swiglu(self.norm_2(x))

        return x


class TransformerKVCache(nn.Module):
    def __init__(self, model: "Transformer", batch_size: int) -> None:
        super().__init__()
        assert len(model.layers) > 0
        assert batch_size > 0

        self.context_length = model.context_length
        self.layers_cache = nn.ModuleList(
            [
                KVCache.for_mha_module(
                    target=transformer_layer.mha,
                    batch_size=batch_size,
                    max_seq_len=self.context_length,
                    dtype=transformer_layer.mha.proj_weights.dtype,
                    device=transformer_layer.mha.proj_weights.device,
                )
                for transformer_layer in model.layers
            ]
        )

    @property
    def position(self) -> int:
        position = self.layers_cache[0].position
        assert all(cache.position == position for cache in self.layers_cache)

        return position

    @property
    def is_full(self) -> bool:
        return self.position >= self.context_length

    def for_layer(self, layer_idx: int) -> KVCache:
        return self.layers_cache[layer_idx]

    def reset(self) -> None:
        for layer in self.layers_cache:
            layer.reset()


class Transformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float,
        context_length: int,
        num_layers: int,
    ) -> None:
        super().__init__()
        self.embeddings = Embedding(vocab_size, d_model)
        self.context_length = context_length

        # We'll reuse RoPE for each of the transformer block
        # It caches rotational matrices which are the same for each layer
        self.rope = RotaryPositionalEmbedding.for_attention_head_params(
            d_model=d_model,
            num_heads=num_heads,
            theta=rope_theta,
            max_seq_len=context_length,
        )

        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    rope=self.rope,
                )
                for _ in range(num_layers)
            ]
        )

        self.out_norm = RMSNorm(d_model)
        self.out_linear = Linear(d_model, vocab_size)

    def forward(
        self,
        tokens: Int[torch.Tensor, "batch seq_len"],
        kv_cache: TransformerKVCache | None = None,
    ) -> Float[torch.Tensor, "batch seq_len vocab_size"]:
        position = 0
        seq_len = tokens.shape[-1]

        # Important:
        # when using KV cache token positions must be shifted
        # otherwise each new incoming tokens slice will start from pos = 0 for RoPE
        if kv_cache is not None:
            assert not torch.is_grad_enabled()
            assert len(kv_cache.layers_cache) == len(self.layers)
            position = kv_cache.position

        assert position + seq_len <= self.context_length

        x = self.embeddings(tokens)
        x_positions = get_token_positions_for(x) + position

        for layer_idx, layer in enumerate(self.layers):
            x = layer(
                x,
                token_positions=x_positions,
                kv_cache=kv_cache.for_layer(layer_idx) if kv_cache is not None else None,
            )

        # Final norm + logits of the next token for each input token
        # Note that casual masking happens in MultiHeadSelfAttention
        x = self.out_norm(x)
        x = self.out_linear(x)

        return x


if __name__ == "__main__":
    transformer_gpt2_xl_like = Transformer(
        vocab_size=50257,
        rope_theta=10000,
        context_length=1024,
        num_layers=48,
        d_model=1600,
        num_heads=25,
        d_ff=4288,
    )

    total_params_num = 0
    total_params_bytes = 0
    for param_name, param in transformer_gpt2_xl_like.named_parameters():
        params_num = param.numel()
        assert param.requires_grad

        total_params_num += params_num
        total_params_bytes += params_num * param.dtype.itemsize

    total_params_megabytes = total_params_bytes / (1024 * 1024)
    print(f"Total trainable params: {total_params_num} ({total_params_megabytes:.2f} MB)")

    b, t, layers_num, d_model, d_ff, vocab_size = 1, 1024, 48, 1600, 4288, 50257
    layer_qkv_projections_flops = (3 + 1) * 2 * b * t * d_model ** 2
    layer_qkv_attention_flops = (1 + 1) * 2 * b * t ** 2 * d_model
    layer_swiglu = 2 * b * t * d_model * 3 * d_ff
    layer_out_flops = 2 * b * t * d_model * vocab_size
    flops_approx = layers_num * (layer_qkv_projections_flops + layer_qkv_attention_flops + layer_swiglu) + layer_out_flops

    with torch.inference_mode():
        with FlopCounterMode(display=False) as counter:
            sampled_input = torch.randint(0, vocab_size, (b, t))
            _ = transformer_gpt2_xl_like(sampled_input)

        flops_measure = counter.get_total_flops()
        print(f"Forward pass measured flops: {flops_measure}, approx (matmul-only) flops: {flops_approx}")
