"""Training and evaluation functions for DecodEHR.

This module provides functions for training the EHR language model,
evaluating perplexity, and computing various metrics.
"""

import math
from collections import defaultdict
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import CHK_DIR, PAD_ID
from .utils import save_checkpoint


def train_language_model(
    model: nn.Module,
    train_dl: DataLoader,
    val_dl: DataLoader,
    *,
    epochs: int = 5,
    lr: float = 3e-4,
    device: str = "cuda",
    vocab: Optional[dict[str, int]] = None,
    mixed_prec: bool = True,
) -> dict[str, list[float]]:
    """Train the DecodEHR language model.

    Args:
        model: The GPTTrajectoryModel to train.
        train_dl: Training data loader.
        val_dl: Validation data loader.
        epochs: Number of training epochs.
        lr: Learning rate.
        device: Device to train on ('cuda' or 'cpu').
        vocab: Vocabulary dictionary for checkpoint saving.
        mixed_prec: Whether to use mixed precision training.

    Returns:
        Dictionary containing training history with 'train_ppl' and 'val_ppl'.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95))
    scaler = torch.cuda.amp.GradScaler(enabled=mixed_prec)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    history: dict[str, list[float]] = defaultdict(list)
    best_ppl = float("inf")

    model.to(device)

    for epoch in range(1, epochs + 1):
        # Training phase
        model.train()
        train_loss = 0.0
        n_samples = 0

        for x, y in tqdm(
            train_dl, desc=f"Epoch {epoch}/{epochs}", leave=False
        ):
            x = x.to(device)
            y = y.to(device).long()

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                "cuda", dtype=torch.float16, enabled=mixed_prec
            ):
                out = model(x)
                loss = criterion(out.view(-1, out.size(-1)), y.view(-1))

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * x.size(0)
            n_samples += x.size(0)

        train_ppl = math.exp(train_loss / max(n_samples, 1))

        # Validation phase
        model.eval()
        val_loss = 0.0
        m_samples = 0

        with torch.no_grad():
            for x, y in val_dl:
                x = x.to(device)
                y = y.to(device).long()
                out = model(x)
                loss = criterion(out.view(-1, out.size(-1)), y.view(-1))
                val_loss += loss.item() * x.size(0)
                m_samples += x.size(0)

        val_ppl = math.exp(val_loss / max(m_samples, 1))

        print(
            f"Epoch {epoch:2d} | train-ppl {train_ppl:8.1f} | val-ppl {val_ppl:8.1f}"
        )

        # Save checkpoint if best validation perplexity
        if val_ppl < best_ppl and math.isfinite(val_ppl):
            best_ppl = val_ppl
            ckpt_path = CHK_DIR / f"DecodEHR_ep{epoch:02d}_ppl{val_ppl:.1f}.pt"
            save_checkpoint(model, epoch, val_ppl, vocab, ckpt_path)

        history["train_ppl"].append(train_ppl)
        history["val_ppl"].append(val_ppl)

    return dict(history)


def evaluate_perplexity(
    model: nn.Module,
    loader: DataLoader,
    device: str = "cuda",
) -> float:
    """Evaluate model perplexity on a dataset.

    Args:
        model: The model to evaluate.
        loader: DataLoader for the evaluation set.
        device: Device to evaluate on.

    Returns:
        Perplexity score (lower is better).
    """
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, reduction="sum")
    model.eval().to(device)
    total_loss = 0.0
    n_tokens = 0

    with torch.no_grad():
        for x, y in tqdm(loader, desc="eval", leave=False):
            x = x.to(device)
            y = y.to(device).long()
            out = model(x)
            loss = criterion(out.view(-1, out.size(-1)), y.view(-1))
            total_loss += loss.item()
            n_tokens += (y != PAD_ID).sum().item()

    if n_tokens == 0:
        return float("inf")

    return math.exp(total_loss / n_tokens)


def evaluate_full_metrics(
    model: nn.Module,
    loader: DataLoader,
    k: int = 5,
    device: str = "cuda",
) -> dict[str, float]:
    """Compute comprehensive evaluation metrics.

    Args:
        model: The model to evaluate.
        loader: DataLoader for the evaluation set.
        k: K value for top-k accuracy.
        device: Device to evaluate on.

    Returns:
        Dictionary containing:
            - ppl: Perplexity
            - nll: Negative log-likelihood
            - bpt: Bits per token
            - acc1: Top-1 accuracy
            - accK: Top-k accuracy
    """
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, reduction="sum")
    model.eval().to(device)

    total_loss = 0.0
    total_tokens = 0
    top1_correct = 0
    topk_correct = 0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device).long()
            out = model(x)

            loss = criterion(out.view(-1, out.size(-1)), y.view(-1))
            total_loss += loss.item()
            total_tokens += (y != PAD_ID).sum().item()

            probs = out.softmax(-1)
            top1_correct += (probs.argmax(-1) == y).sum().item()
            topk_correct += (
                (probs.topk(k)[1] == y.unsqueeze(-1)).any(-1).sum().item()
            )

    nll = total_loss / total_tokens
    ppl = math.exp(nll)
    bpt = nll / math.log(2)
    acc1 = top1_correct / total_tokens
    acck = topk_correct / total_tokens

    return {
        "ppl": ppl,
        "nll": nll,
        "bpt": bpt,
        "acc1": acc1,
        f"acc{k}": acck,
    }
