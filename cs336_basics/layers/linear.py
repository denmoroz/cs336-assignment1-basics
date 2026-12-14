import math

import einops
import torch
import torch.nn as nn


class Linear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weights = nn.Parameter(
            data=torch.empty(out_features, in_features, device=device, dtype=dtype),
            requires_grad=True,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        sigma = math.sqrt(2.0 / (self.in_features + self.out_features))
        torch.nn.init.trunc_normal_(self.weights, mean=0.0, std=sigma, a=-3 * sigma, b=3 * sigma)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # Batched matrix multiplication
        return einops.einsum(input, self.weights, "... in_dim, out_dim in_dim -> ... out_dim")
