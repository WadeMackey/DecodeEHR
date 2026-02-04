"""Data processing functions for DecodEHR.

This module contains functions for loading and processing MIMIC-III
clinical data including admissions, vitals, and lab events.
"""

import json
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .config import (
    CACHE_DIR,
    LAB_ITEMIDS,
    MAX_LEN,
    PAD_ID,
    SEQ_PATH,
    VALUE_BINS,
    VITAL_ITEMIDS,
    VOCAB_PATH,
)


def load_admissions_features(base_dir: str | Path) -> pd.DataFrame:
    """Load and compute basic admission features including approximate age.

    Args:
        base_dir: Path to directory containing ADMISSIONS.csv.gz and
            PATIENTS.csv.gz files.

    Returns:
        DataFrame with columns: SUBJECT_ID, HADM_ID, ADMITTIME, approx_age.
    """
    admissions_path = os.path.join(base_dir, "ADMISSIONS.csv.gz")
    patients_path = os.path.join(base_dir, "PATIENTS.csv.gz")

    df_adm = pd.read_csv(
        admissions_path,
        compression="gzip",
        usecols=["SUBJECT_ID", "HADM_ID", "ADMITTIME"],
    )
    df_pat = pd.read_csv(
        patients_path,
        compression="gzip",
        usecols=["SUBJECT_ID", "DOB"],
    )

    df_merged = pd.merge(df_adm, df_pat, on="SUBJECT_ID", how="inner")

    df_merged["ADMITTIME"] = pd.to_datetime(df_merged["ADMITTIME"])
    df_merged["DOB"] = pd.to_datetime(df_merged["DOB"])
    df_merged["approx_age"] = (
        df_merged["ADMITTIME"].dt.year - df_merged["DOB"].dt.year
    )
    # Cap age at 90 for privacy (standard MIMIC practice)
    df_merged.loc[df_merged["approx_age"] > 89, "approx_age"] = 90

    return df_merged[["SUBJECT_ID", "HADM_ID", "ADMITTIME", "approx_age"]]


def load_vitals_features(
    base_dir: str | Path,
    item_ids: Optional[list[int]] = None,
    chunksize: int = 10_000_000,
) -> pd.DataFrame:
    """Load vital signs from CHARTEVENTS table.

    Args:
        base_dir: Path to directory containing CHARTEVENTS.csv.gz.
        item_ids: List of ITEMID values to filter. Defaults to VITAL_ITEMIDS.
        chunksize: Number of rows to read per chunk for memory efficiency.

    Returns:
        DataFrame with vital sign measurements.
    """
    if item_ids is None:
        item_ids = VITAL_ITEMIDS

    chart_path = os.path.join(base_dir, "CHARTEVENTS.csv.gz")
    vital_rows = []
    usecols = [
        "ROW_ID",
        "SUBJECT_ID",
        "HADM_ID",
        "ITEMID",
        "CHARTTIME",
        "VALUENUM",
    ]

    for chunk in pd.read_csv(
        chart_path, compression="gzip", usecols=usecols, chunksize=chunksize
    ):
        chunk = chunk[chunk["ITEMID"].isin(item_ids)]
        chunk = chunk[chunk["VALUENUM"].notna()]
        vital_rows.append(chunk)
        print(f"Loaded CHARTEVENTS chunk with shape: {chunk.shape}")

    df_vitals = pd.concat(vital_rows, ignore_index=True)
    df_vitals["CHARTTIME"] = pd.to_datetime(df_vitals["CHARTTIME"])

    return df_vitals


def load_lab_events_features(
    base_dir: str | Path,
    lab_item_ids: Optional[list[int]] = None,
    chunksize: int = 5_000_000,
) -> pd.DataFrame:
    """Load lab results from LABEVENTS table.

    Args:
        base_dir: Path to directory containing LABEVENTS.csv.gz.
        lab_item_ids: List of ITEMID values to filter. Defaults to LAB_ITEMIDS.
        chunksize: Number of rows to read per chunk for memory efficiency.

    Returns:
        DataFrame with lab event measurements.
    """
    if lab_item_ids is None:
        lab_item_ids = LAB_ITEMIDS

    labs_path = os.path.join(base_dir, "LABEVENTS.csv.gz")
    lab_rows = []
    usecols = [
        "ROW_ID",
        "SUBJECT_ID",
        "HADM_ID",
        "ITEMID",
        "CHARTTIME",
        "VALUENUM",
    ]

    for chunk in pd.read_csv(
        labs_path, compression="gzip", usecols=usecols, chunksize=chunksize
    ):
        chunk = chunk[chunk["ITEMID"].isin(lab_item_ids)]
        chunk = chunk[chunk["VALUENUM"].notna()]
        lab_rows.append(chunk)
        print(f"Loaded LABEVENTS chunk with shape: {chunk.shape}")

    df_labs = pd.concat(lab_rows, ignore_index=True)
    df_labs["CHARTTIME"] = pd.to_datetime(df_labs["CHARTTIME"])

    return df_labs


def bin_value(itemid: int, val: float) -> str:
    """Bin a clinical measurement value into a discrete category.

    Args:
        itemid: The MIMIC-III ITEMID for the measurement.
        val: The numeric value to bin.

    Returns:
        String representation of the binned value range.
    """
    bins = VALUE_BINS.get(itemid)
    if bins is None:
        return f"value_{int(val)}"

    idx = np.digitize([val], bins)[0]
    low = bins[max(idx - 1, 0)]
    bin_width = bins[1] - bins[0]

    return f"{int(low)}_{int(low + bin_width)}"


def build_token_sequences(
    base_dir: str | Path,
    rebuild: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Build tokenized EHR sequences from raw MIMIC-III data.

    This function loads clinical data, tokenizes events into a sequence format,
    and caches the results for faster subsequent loading.

    Args:
        base_dir: Path to directory containing MIMIC-III CSV files.
        rebuild: If True, rebuild cache even if it exists.

    Returns:
        Tuple of (sequences, sequence_lengths, vocabulary_dict).
    """
    CACHE_DIR.mkdir(exist_ok=True)

    # Check for cached data
    if SEQ_PATH.exists() and not rebuild:
        data = np.load(SEQ_PATH, allow_pickle=True)
        if {"seqs", "lens"}.issubset(data.files):
            seqs = data["seqs"]
            lens = data["lens"]
            with open(VOCAB_PATH) as f:
                vocab = json.load(f)
            return seqs, lens, vocab
        print("Re-building cache dir")
        rebuild = True

    # Load raw data tables
    print("Loading raw tables...")
    df_adm = load_admissions_features(base_dir)
    df_vit = load_vitals_features(base_dir)
    df_lab = load_lab_events_features(base_dir)

    df_all = pd.concat([df_vit, df_lab])
    df_all["CHARTTIME"] = pd.to_datetime(df_all["CHARTTIME"])
    df_all = pd.merge(df_all, df_adm, on=["SUBJECT_ID", "HADM_ID"])

    # Build vocabulary
    print("Building vocab...")
    vocab: dict[str, int] = {"<pad>": PAD_ID, "<unk>": 1}
    next_id = 2

    def add_token(tok: str) -> int:
        nonlocal next_id
        if tok not in vocab:
            vocab[tok] = next_id
            next_id += 1
        return vocab[tok]

    # Build sequences per admission
    sequences = []
    seq_lens = []

    for (subj, hadm), grp in df_all.groupby(["SUBJECT_ID", "HADM_ID"]):
        grp = grp.sort_values("CHARTTIME")
        tokens = []
        prev_t = None

        # Add age token
        age_tok = f"age_{int(grp['approx_age'].iloc[0] // 10 * 10)}"
        tokens.append(add_token(age_tok))

        for _, row in grp.iterrows():
            t = row["CHARTTIME"]

            # Add time delta token if applicable
            if prev_t is not None:
                dt = int((t - prev_t) / pd.Timedelta("1h"))
                if dt > 0:
                    tokens.append(add_token(f"delta_{dt}h"))
            prev_t = t

            # Add item and value tokens
            item = int(row["ITEMID"])
            tok_id = add_token(f"ID_{item}")
            valbin = add_token(f"VAL_{item}_{bin_value(item, row['VALUENUM'])}")
            tokens.extend([tok_id, valbin])

            if len(tokens) >= MAX_LEN:
                break

        sequences.append(np.array(tokens, dtype=np.int32))
        seq_lens.append(len(tokens))

    seq_arr = np.array(sequences, dtype=object)
    lens_arr = np.array(seq_lens, dtype=np.int32)

    # Save to cache
    np.savez_compressed(SEQ_PATH, seqs=seq_arr, lens=lens_arr)
    with open(VOCAB_PATH, "w") as f:
        json.dump(vocab, f)
    print(f"Saved sequences -> {SEQ_PATH} | vocab size={len(vocab):,}")

    return seq_arr, lens_arr, vocab
