#!/usr/bin/env python3
"""Main entry point for DecodEHR training and evaluation.

This script provides command-line interface for training the DecodEHR
language model on MIMIC-III EHR data and evaluating saved checkpoints.

Usage:
    python -m decodehr.main --train
    python -m decodehr.main --load path/to/checkpoint.pt
"""

import argparse
from pathlib import Path

import torch

from .config import BASE_DIR, ensure_directories, initialize_torch_settings
from .data_processing import build_token_sequences
from .dataset import create_data_loaders
from .models import GPTTrajectoryModel, maybe_compile
from .training import evaluate_full_metrics, evaluate_perplexity, train_language_model
from .utils import get_device, load_checkpoint, sample_trajectory
from .visualization import plot_learning_curve, plot_training_metrics


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(
        description="DecodEHR: EHR Trajectory Language Model"
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Run pre-training on MIMIC-III data",
    )
    parser.add_argument(
        "--load",
        type=Path,
        help="Path to checkpoint .pt file to load",
    )
    parser.add_argument(
        "--no-mixed",
        action="store_true",
        help="Disable mixed-precision training and GradScaler",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of training epochs (default: 5)",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Force rebuild of token sequence cache",
    )

    return parser.parse_args()


def run_training(args: argparse.Namespace) -> None:
    """Run the training pipeline.

    Args:
        args: Parsed command-line arguments.
    """
    print("Building token sequences...")
    seqs, seq_lens, vocab = build_token_sequences(
        BASE_DIR, rebuild=args.rebuild_cache
    )

    print(f"Creating data loaders (vocab size: {len(vocab):,})...")
    train_dl, val_dl = create_data_loaders(seqs, len(vocab))

    print("Initializing model...")
    model = GPTTrajectoryModel(len(vocab))
    model = maybe_compile(model)

    device = get_device()
    print(f"Training on device: {device}")

    history = train_language_model(
        model,
        train_dl,
        val_dl,
        epochs=args.epochs,
        device=device,
        vocab=vocab,
        mixed_prec=not args.no_mixed,
    )

    plot_training_metrics(history)


def run_evaluation(args: argparse.Namespace) -> None:
    """Run evaluation on a saved checkpoint.

    Args:
        args: Parsed command-line arguments.
    """
    model, vocab, epoch, best_ppl = load_checkpoint(args.load)
    print(f"\n[ok] Loaded DecodEHR checkpoint (epoch={epoch}, val-ppl={best_ppl:.2f})")

    # Prepare validation loader
    seqs, seq_lens, _ = build_token_sequences(BASE_DIR, rebuild=False)
    _, val_dl = create_data_loaders(seqs, len(vocab), split=0.9)

    device = get_device()

    # Compute fresh perplexity
    val_ppl_now = evaluate_perplexity(model, val_dl, device=device)
    print(f"[eval] validation perplexity (recomputed) = {val_ppl_now:.2f}")

    # Check for stored history in checkpoint
    ckpt_data = torch.load(args.load, map_location="cpu")
    if "hist" in ckpt_data:
        print("\n[plot] Displaying learning curve from checkpoint...")
        plot_learning_curve(ckpt_data["hist"])

    # Quick qualitative sample
    print("\n[sample] synthetic trajectory snapshot:")
    print(sample_trajectory(model, vocab, device=device))

    # Full metrics
    print("\n[metrics] Computing full evaluation metrics...")
    metrics = evaluate_full_metrics(model, val_dl, k=5, device=device)
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")


def main() -> None:
    """Main entry point."""
    initialize_torch_settings()
    ensure_directories()

    args = parse_args()

    if args.train:
        run_training(args)
    elif args.load:
        run_evaluation(args)
    else:
        print("Please specify --train or --load <checkpoint>")
        print("Run with --help for more options.")


if __name__ == "__main__":
    main()
