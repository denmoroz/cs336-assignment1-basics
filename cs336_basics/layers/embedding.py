import torch
import torch.nn as nn


class Embedding(nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        embeddings_dim: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embeddings_dim = embeddings_dim
        self.weights = nn.Parameter(
            data=torch.empty(num_embeddings, embeddings_dim, device=device, dtype=dtype),
            requires_grad=True,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        torch.nn.init.trunc_normal_(self.weights, mean=0.0, std=1.0, a=-3.0, b=3.0)

    def forward(self, tokens_idx: torch.Tensor) -> torch.Tensor:
       assert tokens_idx.dim() == 2 and tokens_idx.dtype == torch.int64
       return self.weights[tokens_idx]
