"""Configuration constants for DecodEHR.

This module contains all configuration constants, hyperparameters,
and clinical item IDs used throughout the DecodEHR package.
"""

from pathlib import Path

import numpy as np
import torch

# Paths
BASE_DIR = Path(__file__).parent.parent
CACHE_DIR = BASE_DIR / "cache"
VOCAB_PATH = CACHE_DIR / "vocab.json"
SEQ_PATH = CACHE_DIR / "ehr_sequences.npz"
CHK_DIR = BASE_DIR / "checkpoints"

# Model hyperparameters
MAX_LEN = 4096
PAD_ID = 0
BATCH_SIZE = 12
SEED = 42

# Model architecture defaults
DEFAULT_D_MODEL = 256
DEFAULT_N_LAYER = 12
DEFAULT_N_HEAD = 8
DEFAULT_P_DROP = 0.1

# Clinical ITEMIDs for vitals
HEART_RATE_ITEMIDS = [220045]
MAP_ITEMIDS = [220181, 51]
TEMP_ITEMIDS = [223761, 678]
RR_ITEMIDS = [220210]

# Clinical ITEMIDs for labs
WBC_ITEMIDS = [51300]
PLATELET_ITEMIDS = [51265]

# Combined ITEMID lists
VITAL_ITEMIDS = HEART_RATE_ITEMIDS + MAP_ITEMIDS + TEMP_ITEMIDS + RR_ITEMIDS
LAB_ITEMIDS = WBC_ITEMIDS + PLATELET_ITEMIDS

# Quantile bin edges pre-computed for value-dense ITEMIDs
VALUE_BINS = {
    220045: np.arange(40, 150, 5),    # Heart Rate
    220181: np.arange(40, 120, 5),    # MAP
    223761: np.arange(34, 41, 1),     # Temperature
    220210: np.arange(8, 40, 2),      # Respiratory Rate
    51300: np.array([2, 4, 6, 8, 10, 14, 18, 22]),      # WBC
    51265: np.array([50, 100, 150, 200, 250, 300, 350, 400]),  # Platelets
}


def initialize_torch_settings() -> None:
    """Initialize PyTorch global settings for optimal performance."""
    torch.set_float32_matmul_precision("medium")
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.manual_seed(SEED)


def ensure_directories() -> None:
    """Create necessary directories if they don't exist."""
    CACHE_DIR.mkdir(exist_ok=True)
    CHK_DIR.mkdir(exist_ok=True)
