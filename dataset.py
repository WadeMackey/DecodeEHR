"""PyTorch Dataset and DataLoader utilities for DecodEHR.

This module provides the EHRLanguageDataset class for handling tokenized
EHR sequences and factory functions for creating train/validation data loaders.
"""

from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .config import BATCH_SIZE, MAX_LEN, PAD_ID


class EHRLanguageDataset(Dataset):
    """PyTorch Dataset for EHR language modeling.

    This dataset handles tokenized EHR sequences for autoregressive
    language model training. It pads sequences to a fixed length and
    creates input-target pairs for next-token prediction.

    Attributes:
        seqs: List of tokenized sequences as tensors.
        vsz: Vocabulary size.
        max_len: Maximum sequence length.
    """

    def __init__(
        self,
        seqs: Sequence[np.ndarray],
        vocab_size: int,
        max_len: int = MAX_LEN,
    ) -> None:
        """Initialize the dataset.

        Args:
            seqs: Sequence of numpy arrays containing token IDs.
            vocab_size: Size of the vocabulary.
            max_len: Maximum sequence length for padding/truncation.
        """
        self.seqs = [torch.from_numpy(s) for s in seqs]
        self.vsz = vocab_size
        self.max_len = max_len

    def __len__(self) -> int:
        """Return the number of sequences in the dataset."""
        return len(self.seqs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Get a single input-target pair.

        Args:
            idx: Index of the sequence to retrieve.

        Returns:
            Tuple of (input_sequence, target_sequence) where target is
            shifted by one position for next-token prediction.
        """
        s = self.seqs[idx]

        # Pad or truncate to max_len
        if len(s) < self.max_len:
            pad = torch.full(
                (self.max_len - len(s),), PAD_ID, dtype=torch.long
            )
            s = torch.cat([s, pad])
        else:
            s = s[: self.max_len]

        # Return input (all but last) and target (all but first)
        return s[:-1], s[1:]


def create_data_loaders(
    seqs: np.ndarray,
    vocab_size: int,
    split: float = 0.1,
    batch_size: int = BATCH_SIZE,
    num_workers: int = 8,
    prefetch_factor: int = 4,
) -> tuple[DataLoader, DataLoader]:
    """Create train and validation DataLoaders.

    Args:
        seqs: Array of tokenized sequences.
        vocab_size: Size of the vocabulary.
        split: Fraction of data to use for validation.
        batch_size: Batch size for training.
        num_workers: Number of worker processes for data loading.
        prefetch_factor: Number of batches to prefetch per worker.

    Returns:
        Tuple of (train_loader, validation_loader).
    """
    idxs = np.arange(len(seqs))
    np.random.shuffle(idxs)

    split_at = int(len(seqs) * (1 - split))
    train_idxs = idxs[:split_at]
    val_idxs = idxs[split_at:]

    train_dataset = EHRLanguageDataset(
        [seqs[i] for i in train_idxs], vocab_size
    )
    val_dataset = EHRLanguageDataset([seqs[i] for i in val_idxs], vocab_size)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
    )

    return train_loader, val_loader
