from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from cs336_basics.training.utils import get_learning_rate_for


class CosineAnnealingWithWarmup(LRScheduler):
    def __init__(
        self,
        optimizer: Optimizer,
        min_learning_rate: float,
        warmup_iters: int,
        cosine_cycle_iters: int,
        last_epoch: int = -1,
    ) -> None:
        assert 0 <= warmup_iters < cosine_cycle_iters
        assert min_learning_rate >= 0.0

        self.min_learning_rate = min_learning_rate
        self.warmup_iters = warmup_iters
        self.cosine_cycle_iters = cosine_cycle_iters

        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> list[float]:
        return [
            get_learning_rate_for(
                it=self.last_epoch,
                max_learning_rate=base_lr,
                min_learning_rate=self.min_learning_rate,
                warmup_iters=self.warmup_iters,
                cosine_cycle_iters=self.cosine_cycle_iters,
            )
            for base_lr in self.base_lrs
        ]
