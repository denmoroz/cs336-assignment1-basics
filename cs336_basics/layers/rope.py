import einops
import torch
import torch.nn as nn

from jaxtyping import Float, Int


def get_rotation_angles(theta: float, d_k: int, max_seq_len: int, dtype: torch.dtype | None = None) -> torch.Tensor:
    assert d_k > 0 and d_k % 2 == 0
    assert theta > 0
    assert dtype is None or dtype.is_floating_point

    pair_pos_k = torch.arange(start=1, end=d_k // 2 + 1).to(dtype=dtype)
    pair_angles_k_inv = 1.0 / torch.pow(theta, (2 * pair_pos_k - 2) / d_k)

    token_pos_i = torch.arange(start=0, end=max_seq_len).to(dtype=dtype)

    result = einops.einsum(token_pos_i, pair_angles_k_inv, "i, j -> i j")
    assert result.shape == (max_seq_len, d_k // 2)

    return result


def get_rotation_matrices(theta: float, d_k: int, max_seq_len: int, dtype: torch.dtype | None = None) -> torch.Tensor:
    rotation_angles = get_rotation_angles(theta, d_k, max_seq_len, dtype=dtype)

    rotation_angles_cos = torch.cos(rotation_angles)
    rotation_angles_sin = torch.sin(rotation_angles)

    result = torch.stack(
        tensors=(rotation_angles_cos, -rotation_angles_sin, rotation_angles_sin, rotation_angles_cos),
        dim=-1
    )
    assert result.shape == (max_seq_len, d_k // 2, 4)

    result = einops.rearrange(result, "i j (k m) -> i j k m", k=2, m=2)
    assert result.shape == (max_seq_len, d_k // 2, 2, 2)

    return result


class RotaryPositionalEmbedding(nn.Module):
    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()

        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len

        self.register_buffer(
            name="rotation_matrices",
            tensor=get_rotation_matrices(theta, d_k, max_seq_len, dtype=dtype).to(device=device),
            persistent=False,
        )

    @classmethod
    def for_attention_head_params(
        cls,
        d_model: int,
        num_heads: int,
        theta: float,
        max_seq_len: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> "RotaryPositionalEmbedding":
        return cls(
            d_k=d_model // num_heads,
            theta=theta,
            max_seq_len=max_seq_len,
            dtype=dtype,
            device=device,
        )

    def forward(
        self,
        x: Float[torch.Tensor, "... sequence_length d_k"],
        token_positions: Int[torch.Tensor, "... sequence_length"],
    ) -> Float[torch.Tensor, "... sequence_length d_k"]:
        token_matrices_r = self.rotation_matrices[token_positions]

        x_pairs = einops.rearrange(x,"... seq_len (half_d_k pair) -> ... seq_len half_d_k pair", pair=2)
        x_pairs_rotated = einops.einsum(token_matrices_r, x_pairs, "... half_d_k i j, ... half_d_k j -> ... half_d_k i")

        x_rotated = einops.rearrange(x_pairs_rotated,"... half_d_k pair -> ... (half_d_k pair)")
        assert x_rotated.shape == x.shape

        return x_rotated
