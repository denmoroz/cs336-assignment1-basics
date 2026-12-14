import einops
import torch
import torch.nn as nn

from jaxtyping import Float
from cs336_basics.layers.linear import Linear


class SwiGLU(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int | None = None,
        d_ff_multiple_of: int = 64,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.d_model = d_model

        if d_ff is not None:
            self.d_ff = d_ff
            self.d_ff_multiple_of = None
        else:
            hidden_dim_size = int(8 * d_model / 3)
            hidden_dim_size = d_ff_multiple_of * ((hidden_dim_size + d_ff_multiple_of - 1) // d_ff_multiple_of)
            assert hidden_dim_size % d_ff_multiple_of == 0

            self.d_ff = hidden_dim_size
            self.d_ff_multiple_of = d_ff_multiple_of

        # Gate and value projections together
        self.down_proj = Linear(in_features=self.d_model, out_features=2 * self.d_ff, device=device, dtype=dtype)
        self.up_proj = Linear(in_features=self.d_ff, out_features=self.d_model, device=device, dtype=dtype)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        for linear_layer in (self.down_proj, self.up_proj):
            linear_layer.reset_parameters()

    def forward(self, x: Float[torch.Tensor, "b t d_model"]) -> Float[torch.Tensor, "b t d_model"]:
        x_down = self.down_proj(x)
        x_down_gate, x_down_value = einops.rearrange(x_down,"b t (p d_ff) -> p b t d_ff", p=2)

        x_down_gate_silu = x_down_gate * torch.sigmoid(x_down_gate)
        x_down_swiglu = x_down_gate_silu * x_down_value

        x_up = self.up_proj(x_down_swiglu)
        assert x_up.shape == x.shape

        return x_up
