# DecodEHR

A lightweight, decoder-only Transformer for modeling Electronic Health Record (EHR) trajectories. DecodEHR is designed to be pre-trained on consumer-grade GPUs while capturing complex clinical dynamics from ICU data.

## Overview

Intensive care units generate massive amounts of multi-modal data representing patient vitals, lab events, and diagnostic codes. Traditional deep learning models require task-specific architectures that cannot adapt to this data complexity. DecodEHR addresses this challenge with a GPT-style language model that learns to predict the next clinical observation, internalizing physiological dynamics, treatment patterns, and temporal context without manual feature engineering.

### Key Features

- **Compact Architecture**: ~40M parameters with 12 transformer layers and 256-dimensional embeddings
- **Consumer GPU Training**: Designed to train on a single 24GB GPU
- **Flash Attention**: Leverages PyTorch's scaled dot-product attention for efficient training
- **Hybrid Tokenization**: Encodes clinical events as ITEMID-value pairs with relative time markers
- **Mixed Precision**: Supports FP16 training with automatic gradient scaling

### Results

| Metric | Value |
|--------|-------|
| Validation Perplexity | 7.6 |
| Bits per Token | ~2.9 |
| Entropy Reduction | 85% vs random baseline |
| Top-5 Accuracy | 76.8% |

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd HRP

# Install dependencies
pip install torch numpy pandas matplotlib tqdm scikit-learn
```

### Requirements

- Python 3.10+
- PyTorch 2.0+ (for Flash Attention support)
- CUDA-capable GPU with 24GB+ VRAM (recommended)
- MIMIC-III dataset access (requires PhysioNet credentialing)

## Quick Start

### Training

```bash
# Pre-train on MIMIC-III data
python -m decodehr --train --epochs 5

# Train without mixed precision (for debugging)
python -m decodehr --train --no-mixed

# Rebuild token cache from raw data
python -m decodehr --train --rebuild-cache
```

### Evaluation

```bash
# Load and evaluate a checkpoint
python -m decodehr --load checkpoints/DecodEHR_ep05_ppl7.6.pt
```

### Python API

```python
from decodehr import (
    GPTTrajectoryModel,
    build_token_sequences,
    create_data_loaders,
    train_language_model,
    sample_trajectory,
)

# Build tokenized sequences from MIMIC-III
seqs, lens, vocab = build_token_sequences('/path/to/mimic-iii')

# Create data loaders
train_dl, val_dl = create_data_loaders(seqs, len(vocab))

# Initialize model
model = GPTTrajectoryModel(len(vocab))

# Train
history = train_language_model(
    model, train_dl, val_dl,
    epochs=5,
    device='cuda',
    vocab=vocab,
)

# Generate synthetic trajectory
trajectory = sample_trajectory(model, vocab)
print(trajectory)
```

## Architecture

DecodEHR uses a narrow-but-deep decoder-only Transformer optimized for clinical signal capture:

```
Input Tokens (vocab ~120k)
    │
    ▼
┌─────────────────────────┐
│  Token Embedding (256)  │
│  + Positional Embedding │
└─────────────────────────┘
    │
    ▼
┌─────────────────────────┐
│  12x Transformer Blocks │
│  ├─ Multi-Head Attention│
│  │   (8 heads, causal)  │
│  ├─ Feed-Forward (1024) │
│  └─ LayerNorm + Residual│
└─────────────────────────┘
    │
    ▼
┌─────────────────────────┐
│  Layer Norm + Linear    │
│  → Vocabulary Logits    │
└─────────────────────────┘
```

### Tokenization Pipeline

Raw MIMIC-III data is transformed into a unified token sequence:

```
MIMIC-III Tables → Single Event Row → Token Sequence
                   (SUBJ, ITEMID,     (age + Δt + ID + VAL)
                    VAL, CHARTTIME)

Example sequence:
age_60 ID_51265 VAL_51265_200_250 delta_14h ID_678 VAL_678_value_100 ...
```

**Token Types:**
- `age_XX`: Demographic prefix (decade-bucketed)
- `ID_XXXXX`: Clinical item identifier
- `VAL_XXXXX_bin`: Discretized measurement value
- `delta_Xh`: Time gap between events (clipped at 24h)

## Project Structure

```
decodehr/
├── __init__.py          # Package exports
├── __main__.py          # Entry point for python -m
├── config.py            # Constants and hyperparameters
├── data_processing.py   # MIMIC-III loading and tokenization
├── dataset.py           # PyTorch Dataset and DataLoader
├── models.py            # Transformer architectures
├── training.py          # Training loop and evaluation
├── utils.py             # Checkpoint and sampling utilities
├── visualization.py     # Plotting functions
└── main.py              # CLI interface
```

## Data Requirements

DecodEHR expects MIMIC-III CSV files in the base directory:

```
HRP/
├── ADMISSIONS.csv.gz
├── PATIENTS.csv.gz
├── CHARTEVENTS.csv.gz
├── LABEVENTS.csv.gz
└── decodehr/
```

The model uses the following clinical measurements:

| Category | ITEMIDs | Description |
|----------|---------|-------------|
| Heart Rate | 220045 | Beats per minute |
| MAP | 220181, 51 | Mean arterial pressure |
| Temperature | 223761, 678 | Body temperature |
| Respiratory Rate | 220210 | Breaths per minute |
| WBC | 51300 | White blood cell count |
| Platelets | 51265 | Platelet count |

## Configuration

Key hyperparameters in `config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `MAX_LEN` | 4096 | Maximum sequence length |
| `BATCH_SIZE` | 12 | Training batch size |
| `DEFAULT_D_MODEL` | 256 | Embedding dimension |
| `DEFAULT_N_LAYER` | 12 | Number of transformer layers |
| `DEFAULT_N_HEAD` | 8 | Attention heads |
| `DEFAULT_P_DROP` | 0.1 | Dropout probability |

## Future Work

- Lightweight adapters for institution-specific fine-tuning
- Conditioning on medication and clinical note embeddings
- Evaluation on larger, multi-site datasets
- Integration with bedside decision-support systems

## Citation

```bibtex
@article{mackey2024decodehr,
  title={EHR-Based GPT: DecodEHR},
  author={Mackey, Wade},
  institution={University of Texas at Austin},
  year={2024}
}
```

## References

1. Suresh, S.K. and Shunmugapriya, P. (2024). *Towards smaller, faster decoder-only transformers: Architectural variants and their implications.* arXiv:2404.14462

2. Yang, Z., Mitra, A., Liu, W. et al. (2023). *TransformEHR: transformer-based encoder-decoder generative model to enhance prediction of disease outcomes using electronic health records.* Nature Communications 14, 7857.

## License

This project is for research and educational purposes. MIMIC-III data access requires PhysioNet credentialing and adherence to the MIMIC-III data use agreement.
