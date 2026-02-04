"""Visualization functions for DecodEHR.

This module provides plotting utilities for training metrics
and model evaluation.
"""

from typing import Any

import matplotlib.pyplot as plt


def plot_learning_curve(history: dict[str, list[float]]) -> None:
    """Plot training and validation perplexity over epochs.

    Args:
        history: Dictionary containing 'train_ppl' and 'val_ppl' lists.
    """
    epochs = range(1, len(history["train_ppl"]) + 1)

    plt.figure(figsize=(6, 4))
    plt.plot(epochs, history["train_ppl"], label="Train")
    plt.plot(epochs, history["val_ppl"], label="Val")
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("Perplexity")
    plt.title("DecodEHR Learning Curve")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_training_metrics(history: dict[str, list[float]]) -> None:
    """Plot comprehensive training metrics over epochs.

    Args:
        history: Dictionary containing 'train_ppl' and 'val_ppl' lists.
    """
    epochs = range(1, len(history["train_ppl"]) + 1)

    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history["train_ppl"], label="Train Perplexity")
    plt.plot(epochs, history["val_ppl"], label="Val Perplexity")
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("Perplexity")
    plt.title("Language-model Learning Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_metrics_comparison(
    metrics: dict[str, Any],
    title: str = "Model Evaluation Metrics",
) -> None:
    """Plot a bar chart comparing different evaluation metrics.

    Args:
        metrics: Dictionary of metric names to values.
        title: Title for the plot.
    """
    # Filter to numeric metrics only
    numeric_metrics = {
        k: v for k, v in metrics.items() if isinstance(v, (int, float))
    }

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(numeric_metrics.keys(), numeric_metrics.values())

    ax.set_ylabel("Value")
    ax.set_title(title)

    # Add value labels on bars
    for bar, value in zip(bars, numeric_metrics.values()):
        height = bar.get_height()
        ax.annotate(
            f"{value:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()
    plt.show()
