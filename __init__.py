"""DecodEHR: EHR Trajectory Language Model.

A GPT-style language model for modeling Electronic Health Record (EHR)
trajectories from MIMIC-III clinical data.

Example usage:
    from decodehr import GPTTrajectoryModel, build_token_sequences
    from decodehr import create_data_loaders, train_language_model

    # Build sequences from MIMIC-III data
    seqs, lens, vocab = build_token_sequences('/path/to/mimic')

    # Create data loaders
    train_dl, val_dl = create_data_loaders(seqs, len(vocab))

    # Initialize and train model
    model = GPTTrajectoryModel(len(vocab))
    history = train_language_model(model, train_dl, val_dl)
"""

__version__ = "0.1.0"

# Config exports
from .config import (
    BASE_DIR,
    BATCH_SIZE,
    CHK_DIR,
    LAB_ITEMIDS,
    MAX_LEN,
    PAD_ID,
    SEED,
    VITAL_ITEMIDS,
    ensure_directories,
    initialize_torch_settings,
)

# Data processing exports
from .data_processing import (
    bin_value,
    build_token_sequences,
    load_admissions_features,
    load_lab_events_features,
    load_vitals_features,
)

# Dataset exports
from .dataset import EHRLanguageDataset, create_data_loaders

# Model exports
from .models import (
    FlashAttentionBlock,
    GPTTrajectoryModel,
    VanillaAttentionBlock,
    maybe_compile,
)

# Training exports
from .training import (
    evaluate_full_metrics,
    evaluate_perplexity,
    train_language_model,
)

# Utility exports
from .utils import (
    get_device,
    load_checkpoint,
    sample_trajectory,
    save_checkpoint,
)

# Visualization exports
from .visualization import (
    plot_learning_curve,
    plot_metrics_comparison,
    plot_training_metrics,
)

__all__ = [
    # Version
    "__version__",
    # Config
    "BASE_DIR",
    "BATCH_SIZE",
    "CHK_DIR",
    "LAB_ITEMIDS",
    "MAX_LEN",
    "PAD_ID",
    "SEED",
    "VITAL_ITEMIDS",
    "ensure_directories",
    "initialize_torch_settings",
    # Data processing
    "bin_value",
    "build_token_sequences",
    "load_admissions_features",
    "load_lab_events_features",
    "load_vitals_features",
    # Dataset
    "EHRLanguageDataset",
    "create_data_loaders",
    # Models
    "FlashAttentionBlock",
    "GPTTrajectoryModel",
    "VanillaAttentionBlock",
    "maybe_compile",
    # Training
    "evaluate_full_metrics",
    "evaluate_perplexity",
    "train_language_model",
    # Utilities
    "get_device",
    "load_checkpoint",
    "sample_trajectory",
    "save_checkpoint",
    # Visualization
    "plot_learning_curve",
    "plot_metrics_comparison",
    "plot_training_metrics",
]
