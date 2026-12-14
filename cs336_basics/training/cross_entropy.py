import torch
from torch import Tensor
from jaxtyping import Float, Int


def cross_entropy_with_logits(
    logits: Float[Tensor, "... vocab_size"],
    targets: Int[Tensor, "..."],
) -> Float[Tensor, ""]:
    logits = logits - logits.max(dim=-1, keepdim=True)[0]
    logits_log_sum_exp = torch.log(torch.exp(logits).sum(dim=-1))

    # For each target x_[i+1] get its logit o[x[i+1]]
    targets_logits = logits.gather(dim=-1, index=targets.unsqueeze(dim=-1)).squeeze(dim=-1)
    assert targets_logits.shape == logits_log_sum_exp.shape == targets.shape

    return -(targets_logits - logits_log_sum_exp).mean()
