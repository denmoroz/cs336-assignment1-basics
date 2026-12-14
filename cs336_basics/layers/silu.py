import torch

from torch import nn
from torch import Tensor
from jaxtyping import Float


class SiLU(nn.Module):
    def forward(self, features: Float[Tensor, " ..."]) -> Float[Tensor, " ..."]:
        return torch.sigmoid(features) * features
