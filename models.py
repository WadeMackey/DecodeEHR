"""Neural network model architectures for DecodEHR.

This module contains the transformer-based language model architectures
for EHR trajectory modeling, including Flash Attention and vanilla
attention implementations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import (
    DEFAULT_D_MODEL,
    DEFAULT_N_HEAD,
    DEFAULT_N_LAYER,
    DEFAULT_P_DROP,
    MAX_LEN,
)

# Flag indicating whether Flash Attention is available
HAS_FLASH = True


class FlashAttentionBlock(nn.Module):
    """Transformer block using Flash Attention for efficient computation.

    This block implements multi-head self-attention using PyTorch's
    scaled_dot_product_attention with causal masking, followed by
    a feed-forward network.

    Attributes:
        d_model: Model dimension.
        n_head: Number of attention heads.
        qkv: Linear projection for queries, keys, and values.
        proj: Output projection.
        dropout: Dropout layer.
        ff: Feed-forward network.
    """

    def __init__(
        self,
        d_model: int,
        n_head: int,
        p_drop: float,
    ) -> None:
        """Initialize the Flash Attention block.

        Args:
            d_model: Model dimension.
            n_head: Number of attention heads.
            p_drop: Dropout probability.
        """
        super().__init__()
        self.d_model = d_model
        self.n_head = n_head

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(p_drop)

        self.ff = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the attention block.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model).

        Returns:
            Output tensor of shape (batch, seq_len, d_model).
        """
        batch_size, seq_len, _ = x.shape

        # Compute Q, K, V
        qkv = self.qkv(x).view(
            batch_size, seq_len, 3, self.n_head, self.d_model // self.n_head
        )
        q, k, v = qkv.unbind(dim=2)

        # Flash attention with causal masking
        attn = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout.p, is_causal=True
        )

        # Project and residual connection
        x = x + self.proj(attn.reshape(batch_size, seq_len, -1))

        # Feed-forward and residual connection
        x = x + self.ff(x)

        return x


class VanillaAttentionBlock(nn.Module):
    """Transformer block using standard PyTorch attention.

    This block provides a fallback when Flash Attention is not available,
    using nn.TransformerDecoderLayer for self-attention.

    Attributes:
        attn: PyTorch TransformerDecoderLayer module.
    """

    def __init__(
        self,
        d_model: int,
        n_head: int,
        p_drop: float,
    ) -> None:
        """Initialize the Vanilla Attention block.

        Args:
            d_model: Model dimension.
            n_head: Number of attention heads.
            p_drop: Dropout probability.
        """
        super().__init__()
        self.attn = nn.TransformerDecoderLayer(
            d_model,
            n_head,
            4 * d_model,
            dropout=p_drop,
            batch_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the attention block.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model).

        Returns:
            Output tensor of shape (batch, seq_len, d_model).
        """
        return self.attn(x, x)


class GPTTrajectoryModel(nn.Module):
    """GPT-style language model for EHR trajectory modeling.

    This model uses a stack of transformer blocks to predict the next
    token in a sequence of EHR events. It supports both Flash Attention
    and vanilla attention backends.

    Attributes:
        tok_emb: Token embedding layer.
        pos_emb: Learnable positional embeddings.
        blocks: Stack of transformer blocks.
        ln_f: Final layer normalization.
        head: Output projection to vocabulary.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = DEFAULT_D_MODEL,
        n_layer: int = DEFAULT_N_LAYER,
        n_head: int = DEFAULT_N_HEAD,
        p_drop: float = DEFAULT_P_DROP,
        use_flash: bool = True,
    ) -> None:
        """Initialize the GPT Trajectory Model.

        Args:
            vocab_size: Size of the token vocabulary.
            d_model: Model dimension.
            n_layer: Number of transformer layers.
            n_head: Number of attention heads.
            p_drop: Dropout probability.
            use_flash: Whether to use Flash Attention (if available).
        """
        super().__init__()

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.randn(MAX_LEN, d_model) * 0.02)

        # Build transformer blocks
        self.blocks = nn.ModuleList()
        block_class = (
            FlashAttentionBlock if (use_flash and HAS_FLASH) else VanillaAttentionBlock
        )

        for _ in range(n_layer):
            self.blocks.append(block_class(d_model, n_head, p_drop))

        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model.

        Args:
            x: Input token IDs of shape (batch, seq_len).

        Returns:
            Logits of shape (batch, seq_len, vocab_size).
        """
        # Embed tokens and add positional embeddings
        tok = self.tok_emb(x) + self.pos_emb[: x.size(1)]

        # Pass through transformer blocks
        for blk in self.blocks:
            tok = blk(tok)

        # Final layer norm and projection
        tok = self.ln_f(tok)
        return self.head(tok)


def maybe_compile(
    model: nn.Module,
    mode: str = "reduce-overhead",
) -> nn.Module:
    """Attempt to compile the model with torch.compile for better performance.

    Args:
        model: The model to compile.
        mode: Compilation mode for torch.compile.

    Returns:
        Compiled model if Triton is available, otherwise the original model.
    """
    try:
        import triton  # noqa: F401
        import torch._inductor  # noqa: F401

        return torch.compile(model, mode=mode)
    except (ImportError, RuntimeError):
        print("[info] torch.compile skipped (Triton not available)")
        return model
