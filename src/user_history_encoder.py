"""User history encoder for two-tower retrieval in recommender systems.

Encodes a user interaction history `[B, H, DI]` (newest item at index 0) into
`[B, 2, DI]` via:
  1. Masked mean-pooling over valid (non-padded) history positions, and
  2. Stacked pre-LN multi-head self-attention + residual + FFN blocks with
     standard sinusoidal positional encoding (shared sin/cos frequency pairs)
     and safe handling of all-padded rows.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn


class _PreLNAttentionBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
        )

    def forward(
        self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        h = self.norm1(x)
        # PyTorch MHA produces NaNs if an entire row in key_padding_mask is True.
        all_pad = None
        safe_mask = key_padding_mask
        if key_padding_mask is not None:
            all_pad = key_padding_mask.all(dim=1)  # [B]
            if all_pad.any():
                safe_mask = key_padding_mask.clone()
                safe_mask[all_pad, 0] = False
        attn_out, _ = self.attn(h, h, h, key_padding_mask=safe_mask, need_weights=False)
        if all_pad is not None and all_pad.any():
            attn_out = attn_out.masked_fill(all_pad[:, None, None], 0.0)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        if key_padding_mask is not None:
            x = x.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)
        return x


class UserHistoryEncoder(nn.Module):
    """Given user history `[B, H, DI]` (newest at index 0), returns `[B, 2, DI]`."""

    def __init__(
        self,
        item_id_embedding_dim: int,
        history_len: int,
        num_attention_heads: int = 4,
        num_attention_layers: int = 2,
        use_positional_encoding: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if item_id_embedding_dim % num_attention_heads != 0:
            raise ValueError(
                f"item_id_embedding_dim ({item_id_embedding_dim}) must be divisible "
                f"by num_attention_heads ({num_attention_heads})"
            )
        self.item_id_embedding_dim = item_id_embedding_dim
        self.history_len = history_len
        self.num_attention_heads = num_attention_heads
        self.num_attention_layers = num_attention_layers
        self.use_positional_encoding = use_positional_encoding

        if self.use_positional_encoding:
            pe = self.positional_encoding(seq_len=history_len, d_model=item_id_embedding_dim)
            # Flip so newest item (index 0) aligns with the final PE position.
            self.register_buffer("positional_embeddings", pe.flip([0]))
        else:
            self.register_buffer("positional_embeddings", None)

        self.blocks = nn.ModuleList(
            [
                _PreLNAttentionBlock(
                    d_model=item_id_embedding_dim,
                    num_heads=num_attention_heads,
                    dropout=dropout,
                )
                for _ in range(num_attention_layers)
            ]
        )

    @staticmethod
    def positional_encoding(seq_len: int, d_model: int) -> torch.Tensor:
        """Standard Transformer sinusoidal PE with shared sin/cos frequencies."""
        pe = torch.zeros(seq_len, d_model, dtype=torch.float32)
        pos = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)  # [H, 1]
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )  # [ceil(D/2)]
        pe[:, 0::2] = torch.sin(pos * div_term)
        if d_model > 1:
            pe[:, 1::2] = torch.cos(pos * div_term[: d_model // 2])
        return pe

    def forward(
        self,
        user_history: torch.Tensor,                      # [B, H, DI]
        key_padding_mask: torch.Tensor | None = None,    # [B, H], True = PAD
    ) -> torch.Tensor:
        """Return summary `[B, 2, DI]`: [most_recent_attended, masked_mean_pooled]."""
        H = user_history.size(1)
        if H > self.history_len:
            raise ValueError(f"Sequence length {H} exceeds configured history_len {self.history_len}")

        # Masked mean pooling (prevents zero-pads from shrinking mean norm).
        if key_padding_mask is not None:
            valid = (~key_padding_mask).to(user_history.dtype).unsqueeze(-1)  # [B, H, 1]
            denom = valid.sum(dim=1).clamp(min=1.0)
            mean_pooled = (user_history * valid).sum(dim=1) / denom           # [B, DI]
        else:
            mean_pooled = user_history.mean(dim=1)                            # [B, DI]

        x = user_history
        if self.use_positional_encoding and self.positional_embeddings is not None:
            pe = self.positional_embeddings[:H].to(device=x.device, dtype=x.dtype)
            x = x + pe.unsqueeze(0)
            if key_padding_mask is not None:
                x = x.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)

        for block in self.blocks:
            x = block(x, key_padding_mask=key_padding_mask)

        most_recent = x[:, 0, :]  # [B, DI] (safe even when DI == 1)
        return torch.stack([most_recent, mean_pooled], dim=1)  # [B, 2, DI]

    def get_output_dim(self) -> int:
        return self.item_id_embedding_dim * 2
