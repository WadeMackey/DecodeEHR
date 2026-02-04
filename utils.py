"""Utility functions for DecodEHR.

This module provides checkpoint management, model loading, and
sampling utilities.
"""

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from .config import DEFAULT_D_MODEL, DEFAULT_N_HEAD, DEFAULT_N_LAYER


def save_checkpoint(
    model: nn.Module,
    epoch: int,
    val_ppl: float,
    vocab: Optional[dict[str, int]],
    path: Path,
) -> None:
    """Save a model checkpoint to disk.

    Args:
        model: The model to save.
        epoch: Current training epoch.
        val_ppl: Validation perplexity at this checkpoint.
        vocab: Vocabulary dictionary.
        path: Path to save the checkpoint.
    """
    torch.save(
        {
            "epoch": epoch,
            "val_ppl": val_ppl,
            "model_state": model.state_dict(),
            "vocab": vocab,
        },
        path,
    )
    print(f"[ckpt] saved -> {path}", flush=True)


def load_checkpoint(
    ckpt_file: str | Path,
    d_model: int = DEFAULT_D_MODEL,
    n_layer: int = DEFAULT_N_LAYER,
    n_head: int = DEFAULT_N_HEAD,
) -> tuple[nn.Module, dict[str, int], int, float]:
    """Load a model from a checkpoint file.

    Args:
        ckpt_file: Path to the checkpoint file.
        d_model: Model dimension.
        n_layer: Number of transformer layers.
        n_head: Number of attention heads.

    Returns:
        Tuple of (model, vocab, epoch, val_ppl).
    """
    # Import here to avoid circular dependency
    from .models import GPTTrajectoryModel

    ckpt = torch.load(ckpt_file, map_location="cpu")
    vocab = ckpt["vocab"]

    model = GPTTrajectoryModel(len(vocab), d_model, n_layer, n_head)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    return model, vocab, ckpt["epoch"], ckpt["val_ppl"]


def sample_trajectory(
    model: nn.Module,
    vocab: dict[str, int],
    max_new_tokens: int = 120,
    seed: int = 0,
    start_token: str = "age_60",
    device: str = "cuda",
) -> str:
    """Generate a synthetic EHR trajectory from the model.

    Args:
        model: The trained language model.
        vocab: Vocabulary dictionary mapping tokens to IDs.
        max_new_tokens: Maximum number of tokens to generate.
        seed: Random seed for reproducibility.
        start_token: Starting token for generation.
        device: Device to run generation on.

    Returns:
        String representation of the generated trajectory (first 50 tokens).
    """
    inv_vocab = {v: k for k, v in vocab.items()}
    torch.manual_seed(seed)
    model.eval().to(device)

    # Start with the initial token
    x = torch.tensor([[vocab[start_token]]], device=device)

    for _ in range(max_new_tokens):
        out = model(x)[:, -1, :]
        next_id = torch.multinomial(
            torch.softmax(out, dim=-1), num_samples=1
        )
        x = torch.cat([x, next_id], dim=1)

    tokens = [inv_vocab.get(t.item(), "<unk>") for t in x[0]]

    return " ".join(tokens[:50]) + " ..."


def get_device() -> str:
    """Get the best available device for computation.

    Returns:
        'cuda' if GPU is available, otherwise 'cpu'.
    """
    return "cuda" if torch.cuda.is_available() else "cpu"
