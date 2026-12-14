import os
import torch

from pathlib import Path
from typing import BinaryIO, IO


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
) -> None:
    if not isinstance(out, (IO, BinaryIO)):
        out = Path(out).open("wb")

    with out:
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "iteration": iteration,
            },
            f=out,
        )


def load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    if not isinstance(src, (IO, BinaryIO)):
        src = Path(src).open("rb")

    with src:
        loaded = torch.load(src)
        model.load_state_dict(state_dict=loaded["model"])
        optimizer.load_state_dict(state_dict=loaded["optimizer"])

        return loaded["iteration"]
