import einops
import torch
import torch.nn as nn

from jaxtyping import Float

class RMSNorm(nn.Module):
    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weights = nn.Parameter(
            data=torch.empty(d_model, device=device, dtype=dtype),
            requires_grad=True,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        torch.nn.init.constant_(self.weights, 1.0)

    def forward(self, x: Float[torch.Tensor, "b t d_model"]) -> Float[torch.Tensor, "b t d_model"]:
        input_dtype = x.dtype

        x = x.to(dtype=torch.float32)
        x_rms = torch.sqrt(einops.reduce(x ** 2, "... d_model -> ... 1", reduction="mean") + self.eps)

        result = x / x_rms * self.weights
        assert result.shape == x.shape

        return result.to(dtype=input_dtype)
