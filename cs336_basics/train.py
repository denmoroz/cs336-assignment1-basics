import math
import time

import torch
import typer
import pickle
import random
import numpy as np

from pathlib import Path

from cs336_basics.layers.transformer import Transformer
from cs336_basics.tokenization.tokenizer import Tokenizer
from cs336_basics.training.adamw import AdamW
from cs336_basics.training.lr_scheduler import CosineAnnealingWithWarmup
from cs336_basics.training.data_loader import get_tokens_batch
from cs336_basics.training.data_loader import iter_tokens_batches_with_no_context_overlaps
from cs336_basics.training.checkpoint import save_checkpoint, load_checkpoint
from cs336_basics.training.cross_entropy import cross_entropy_with_logits
from cs336_basics.training.utils import clip_gradients_l2_norms_inplace

app = typer.Typer()


def validate_model_and_save_checkpoint(
    training_step_num: int,
    model: Transformer,
    optimizer: AdamW,
    dataset_valid: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str,
    checkpoints_path: Path,
) -> float:
    started_at = time.monotonic()
    was_training = model.training
    model.eval()

    try:
        with torch.inference_mode():
            batches_iterator = iter_tokens_batches_with_no_context_overlaps(
                dataset=dataset_valid,
                batch_size=batch_size,
                context_length=context_length,
                device=device,
            )

            total_loss_sum = torch.zeros((), device=device, dtype=torch.float32)
            total_tokens_num = 0

            for batch_inputs, batch_targets in batches_iterator:
                batch_logits = model(batch_inputs)
                batch_loss = cross_entropy_with_logits(batch_logits, batch_targets)
                batch_tokens_num = batch_targets.numel()

                # Accumulate token-level negative log-likelihood
                total_loss_sum += batch_loss.to(total_loss_sum.dtype) * batch_tokens_num
                total_tokens_num += batch_tokens_num

            validation_loss = (total_loss_sum / total_tokens_num).item()
            validation_ppl = math.exp(validation_loss)

    finally:
        model.train(was_training)

    checkpoints_path.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoints_path / f"step={training_step_num}_loss={validation_loss:.5f}.ckpt"

    save_checkpoint(
        model=model,
        optimizer=optimizer,
        iteration=training_step_num,
        out=checkpoint_path,
    )

    seconds_elapsed = time.monotonic() - started_at
    print(f"Saved checkpoint to {checkpoint_path}, loss={validation_loss:.5f}, ppl={validation_ppl:.5f}, sec={seconds_elapsed:.5f}")

    return validation_loss


@app.command()
def train(
    tokenizer_path: str = "../data/TinyStoriesV2-GPT4-tokenizer.pkl",
    dataset_path_train: str = "../data/TinyStoriesV2-GPT4-train.bin",
    dataset_path_valid: str = "../data/TinyStoriesV2-GPT4-valid.bin",
    dataset_dtype: str = "uint32",
    batch_size: int = 16,
    context_length: int = 256,
    model_d: int = 512,
    model_d_ff: int = 1344,
    model_num_heads: int = 16,
    model_num_layers: int = 4,
    model_rope_theta: float = 10000,
    model_compile: bool = True,
    steps_num: int = 100000,
    steps_log_num: int = 50,
    validation_steps_num: int = 5000,
    checkpoints_load_from: str | None = None,
    checkpoints_path: str = "../checkpoints",
    lr_max: float = 5e-4,
    lr_min: float = 1e-5,
    lr_warmup_iters: int = 1000,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.95),
    gradients_norm_l2: float | None = 10.0,
    device: str = "mps:0",
    random_seed: int = 1234,
) -> None:
    print(f"Random seed: {random_seed}")
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)

    tokenizer_path = Path(tokenizer_path).resolve()
    print(f"Tokenizer path: {tokenizer_path}")
    assert tokenizer_path.exists() and tokenizer_path.is_file()

    with tokenizer_path.open("rb") as tokenizer_file:
        tokenizer = pickle.load(tokenizer_file)
        assert isinstance(tokenizer, Tokenizer)

    vocab_size = len(tokenizer.vocab)
    print(f"Vocab size: {vocab_size}")

    model = Transformer(
        vocab_size=vocab_size,
        d_model=model_d,
        num_heads=model_num_heads,
        d_ff=model_d_ff,
        rope_theta=model_rope_theta,
        context_length=context_length,
        num_layers=model_num_layers,
    )

    model = model.to(device)

    if model_compile:
        model = torch.compile(model)

    print(f"Model:\n{model}")

    dataset_train = np.memmap(
        filename=dataset_path_train,
        dtype=np.dtype(dataset_dtype),
        mode="r",
    )

    dataset_valid = np.memmap(
        filename=dataset_path_valid,
        dtype=np.dtype(dataset_dtype),
        mode="r",
    )

    for dataset_name, dataset_array in [
        ("train", dataset_train),
        ("valid", dataset_valid),
    ]:
        print(f"Dataset {dataset_name} shape: {dataset_array.shape}, dtype: {dataset_array.dtype}")

    checkpoints_path = Path(checkpoints_path).resolve()
    checkpoints_path.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoints path: {checkpoints_path}")

    training_step_num = 0
    total_tokens_to_be_processed = batch_size * context_length * steps_num
    print(f"Total tokens to be processed during training: {total_tokens_to_be_processed}")

    optimizer = AdamW(
        params=model.parameters(),
        lr=lr_max,
        weight_decay=weight_decay,
        betas=betas,
    )

    # Load checkpoint if any to continue training
    if checkpoints_load_from is not None:
        training_step_num = load_checkpoint(
            src=checkpoints_load_from,
            model=model,
            optimizer=optimizer,
        )

    lr_scheduler = CosineAnnealingWithWarmup(
        optimizer=optimizer,
        min_learning_rate=lr_min,
        warmup_iters=lr_warmup_iters,
        # There is no "flat" region after cosine_cycle_iters
        cosine_cycle_iters=steps_num,
        # To restore learning rate
        last_epoch=training_step_num,
    )

    print(f"Training step: {training_step_num}")

    while training_step_num < steps_num:
        optimizer.zero_grad(set_to_none=True)

        batch_inputs, batch_targets = get_tokens_batch(
            dataset=dataset_train,
            batch_size=batch_size,
            context_length=context_length,
            device=device,
        )

        batch_logits = model(batch_inputs)
        batch_loss = cross_entropy_with_logits(batch_logits, batch_targets)
        batch_loss.backward()

        if training_step_num % steps_log_num == 0:
            curr_loss = batch_loss.item()
            curr_ppl = math.exp(curr_loss)
            curr_lr = optimizer.param_groups[0]["lr"]
            print(f"Step {training_step_num}: loss={curr_loss:.5f}, ppl={curr_ppl:.3f}, lr={curr_lr:.8f}")

        if gradients_norm_l2 is not None:
            clip_gradients_l2_norms_inplace(
                parameters=model.parameters(),
                max_l2_norm=gradients_norm_l2,
            )

        optimizer.step()
        lr_scheduler.step()

        training_step_num += 1

        if training_step_num % validation_steps_num == 0:
            validate_model_and_save_checkpoint(
                training_step_num=training_step_num,
                model=model,
                optimizer=optimizer,
                dataset_valid=dataset_valid,
                batch_size=batch_size,
                context_length=context_length,
                device=device,
                checkpoints_path=checkpoints_path,
            )


if __name__ == "__main__":
    app()
