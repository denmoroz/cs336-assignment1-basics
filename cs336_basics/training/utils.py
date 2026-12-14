import math
import torch

from typing import Iterable


def get_learning_rate_for(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:
    if it < warmup_iters:
        # Warmup stage: linear growth from zero to max_learning_rate
        return it / warmup_iters * max_learning_rate
    elif warmup_iters <= it <= cosine_cycle_iters:
        # Cosine annealing stage from maximum to minimum
        factor = 0.5 * (1.0 + math.cos((it - warmup_iters) / (cosine_cycle_iters - warmup_iters) * math.pi))
        return min_learning_rate + factor * (max_learning_rate - min_learning_rate)
    else:
        return min_learning_rate


@torch.no_grad()
def clip_gradients_l2_norms_inplace(
    parameters: Iterable[torch.nn.Parameter],
    max_l2_norm: float,
    eps: float = 1e-6,
) -> None:
    assert max_l2_norm > 0.0

    grads = [p.grad for p in parameters if p.grad is not None]

    if not grads:
        return

    total_grad_sum_sq = torch.zeros((), device=grads[0].device, dtype=torch.float32)

    for grad in grads:
        # Compute L2 norm in FP32 without materializing squared gradients
        grad_norm = torch.linalg.vector_norm(grad, ord=2, dtype=torch.float32)
        total_grad_sum_sq += grad_norm.square()

    total_grad_norm = total_grad_sum_sq.sqrt()

    scale = max_l2_norm / (total_grad_norm + eps)
    scale.clamp_(max=1.0)

    for grad in grads:
        grad.mul_(scale)
