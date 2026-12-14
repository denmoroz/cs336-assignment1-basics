import math
from typing import Callable, Iterator, Tuple

import torch
from torch.nn import Parameter
from torch.optim import Optimizer


class AdamW(Optimizer):
    def __init__(
        self,
        params: Iterator[Parameter],
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        super().__init__(
            params=params,
            defaults={
                "lr": lr,
                "weight_decay": weight_decay,
                "betas": betas,
                "eps": eps,
            },
        )

        for group in self.param_groups:
            for param in group["params"]:
                self.state[param]["m"] = torch.zeros_like(param)
                self.state[param]["v"] = torch.zeros_like(param)
                self.state[param]["t"] = 1

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = None

        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            alpha = group["lr"]
            lambda_ = group["weight_decay"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                m = self.state[p]["m"]
                v = self.state[p]["v"]
                t = self.state[p]["t"]

                # Gradient of the loss
                p_grad = p.grad

                # Compute adjusted alpha for iteration t
                alpha_t = alpha * math.sqrt(1.0 - beta2 ** t) / (1.0 - beta1 ** t)

                # Apply weight decay
                p.mul_(1.0 - alpha * lambda_)

                # Update the first moment estimate
                m.mul_(beta1)
                m.add_(p_grad, alpha=1.0 - beta1)

                # Update the second moment estimate
                v.mul_(beta2)
                v.addcmul_(p_grad, p_grad, value=1.0 - beta2)

                # Compute denominator
                denominator = torch.sqrt(v)
                denominator.add_(eps)

                # Apply moment-adjusted weight updates
                p.addcdiv_(m, denominator, value=-alpha_t)

                # Update optimizer state for the next iteration
                self.state[p]["t"] += 1

        return loss
