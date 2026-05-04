"""
model.py

Custom decoder-only Transformer Language Model for Q&A generation.
Implements the architecture from "Attention is All You Need" (Vaswani et al., 2017)
using only PyTorch primitives — no nn.Transformer wrapper used.

Components (all built from scratch):
  - Token embedding + sinusoidal positional encoding
  - Scaled Dot-Product Attention
  - Masked Multi-Head Self-Attention (causal / autoregressive mask)
  - Position-wise Feed-Forward Network (two-layer MLP)
  - Layer normalisation + residual connections (Pre-LN style)
  - Output projection to vocabulary logits (weight-tied with embedding)
  - Top-k / top-p autoregressive generation
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Positional Encoding  (Vaswani et al. §3.5)
# ─────────────────────────────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    """
    Fixed sinusoidal positional encoding.
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    Stored as a buffer (not a learnable parameter).
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe       = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10_000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : (B, S, D)  →  (B, S, D)"""
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


# ─────────────────────────────────────────────────────────────────────────────
# Scaled Dot-Product Attention  (Vaswani et al. §3.2.1)
# ─────────────────────────────────────────────────────────────────────────────

class ScaledDotProductAttention(nn.Module):
    """
    Attention(Q, K, V) = softmax( QK^T / sqrt(d_k) ) V
    mask : float tensor  0.0 = ignore,  1.0 = attend
    """

    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        q:    torch.Tensor,
        k:    torch.Tensor,
        v:    torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        d_k    = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        attn = self.dropout(F.softmax(scores, dim=-1))
        return torch.matmul(attn, v)


# ─────────────────────────────────────────────────────────────────────────────
# Multi-Head Self-Attention  (Vaswani et al. §3.2.2)
# ─────────────────────────────────────────────────────────────────────────────

class MultiHeadAttention(nn.Module):
    """
    Projects Q/K/V into `nhead` sub-spaces, runs scaled dot-product attention
    in parallel, concatenates results, projects back to d_model.
    """

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % nhead == 0, \
            f"d_model ({d_model}) must be divisible by nhead ({nhead})"
        self.d_k   = d_model // nhead
        self.nhead = nhead

        self.w_q   = nn.Linear(d_model, d_model, bias=False)
        self.w_k   = nn.Linear(d_model, d_model, bias=False)
        self.w_v   = nn.Linear(d_model, d_model, bias=False)
        self.w_o   = nn.Linear(d_model, d_model)
        self.attn  = ScaledDotProductAttention(dropout)

    def _split_heads(self, t: torch.Tensor) -> torch.Tensor:
        """(B, S, D) → (B, nhead, S, d_k)"""
        B, S, _ = t.shape
        return t.view(B, S, self.nhead, self.d_k).transpose(1, 2)

    def forward(
        self,
        x:    torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """Self-attention: Q = K = V = x.  mask : (B, 1, S, S)."""
        B, S, _ = x.shape
        q = self._split_heads(self.w_q(x))   # (B, H, S, d_k)
        k = self._split_heads(self.w_k(x))
        v = self._split_heads(self.w_v(x))

        out = self.attn(q, k, v, mask)        # (B, H, S, d_k)
        out = out.transpose(1, 2).contiguous().view(B, S, -1)
        return self.w_o(out)


# ─────────────────────────────────────────────────────────────────────────────
# Position-wise Feed-Forward Network  (Vaswani et al. §3.3)
# ─────────────────────────────────────────────────────────────────────────────

class FeedForward(nn.Module):
    """
    FFN(x) = max(0, x W1 + b1) W2 + b2
    d_ff is typically 2× or 4× d_model.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.fc1     = nn.Linear(d_model, d_ff)
        self.fc2     = nn.Linear(d_ff,    d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dropout(F.relu(self.fc1(x))))


# ─────────────────────────────────────────────────────────────────────────────
# Transformer Decoder Block
# ─────────────────────────────────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    """
    Single decoder block:
      1. Masked Multi-Head Self-Attention   (Add & Norm)
      2. Position-wise Feed-Forward         (Add & Norm)

    Uses Pre-LN (LayerNorm before each sub-layer) for training stability.
    """

    def __init__(
        self,
        d_model: int,
        nhead:   int,
        d_ff:    int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.ff        = FeedForward(d_model, d_ff, dropout)
        self.norm1     = nn.LayerNorm(d_model)
        self.norm2     = nn.LayerNorm(d_model)
        self.drop      = nn.Dropout(dropout)

    def forward(
        self,
        x:           torch.Tensor,
        causal_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        # Pre-LN masked self-attention + residual
        x = x + self.drop(self.self_attn(self.norm1(x), causal_mask))
        # Pre-LN feed-forward + residual
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


# ─────────────────────────────────────────────────────────────────────────────
# Full Transformer Language Model
# ─────────────────────────────────────────────────────────────────────────────

class TransformerLM(nn.Module):
    """
    Decoder-only Transformer Language Model.

    Input  : token ids  (B, S)
    Output : logits     (B, S, vocab_size)

    The causal mask ensures position i attends only to positions ≤ i,
    enabling autoregressive generation at inference time.
    """

    def __init__(
        self,
        vocab_size:   int,
        d_model:      int   = 256,
        nhead:        int   = 8,
        num_layers:   int   = 4,
        d_ff:         int   = 512,
        max_len:      int   = 256,
        dropout:      float = 0.1,
        pad_token_id: int   = 0,
    ):
        super().__init__()

        # Store architecture config so checkpoints can reconstruct the model
        self.config = {
            "vocab_size":   vocab_size,
            "d_model":      d_model,
            "nhead":        nhead,
            "num_layers":   num_layers,
            "d_ff":         d_ff,
            "max_len":      max_len,
            "dropout":      dropout,
            "pad_token_id": pad_token_id,
        }

        self.d_model      = d_model
        self.pad_token_id = pad_token_id

        self.token_emb   = nn.Embedding(vocab_size, d_model,
                                        padding_idx=pad_token_id)
        self.pos_enc     = PositionalEncoding(d_model, max_len, dropout)
        self.layers      = nn.ModuleList([
            TransformerBlock(d_model, nhead, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.norm        = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying: share embedding and output projection weights
        # Reduces parameters and often improves language model performance
        self.output_proj.weight = self.token_emb.weight

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    @staticmethod
    def _make_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        """Lower-triangular mask (1=attend, 0=mask)  shape (1, 1, S, S)."""
        return torch.tril(
            torch.ones(seq_len, seq_len, device=device)
        ).unsqueeze(0).unsqueeze(0)

    def forward(
        self,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        input_ids      : (B, S)
        attention_mask : (B, S)  1=real token  0=pad
        Returns logits : (B, S, vocab_size)
        """
        B, S   = input_ids.shape
        device = input_ids.device

        causal = self._make_causal_mask(S, device)            # (1, 1, S, S)
        if attention_mask is not None:
            pad  = attention_mask.unsqueeze(1).unsqueeze(2)   # (B, 1, 1, S)
            mask = causal * pad.float()
        else:
            mask = causal

        x = self.token_emb(input_ids) * math.sqrt(self.d_model)
        x = self.pos_enc(x)

        for layer in self.layers:
            x = layer(x, mask)

        x      = self.norm(x)
        logits = self.output_proj(x)   # (B, S, vocab_size)
        return logits

    @torch.no_grad()
    def generate(
        self,
        input_ids:      torch.Tensor,
        max_new_tokens: int   = 150,
        temperature:    float = 1.0,
        top_k:          int   = 50,
        top_p:          float = 0.9,
        eos_token_id:   int   = None,
    ) -> torch.Tensor:
        """
        Autoregressive generation with top-k / top-p (nucleus) sampling.
        input_ids : (1, prompt_len) on the model's device.
        Returns   : (1, prompt_len + generated_len)
        """
        self.eval()
        generated = input_ids.clone()

        for _ in range(max_new_tokens):
            logits      = self.forward(generated)
            next_logits = logits[:, -1, :] / max(temperature, 1e-8)

            # Top-k filtering
            if top_k > 0:
                top_vals, _ = torch.topk(
                    next_logits, min(top_k, next_logits.size(-1)))
                threshold   = top_vals[:, -1].unsqueeze(-1)
                next_logits = next_logits.masked_fill(
                    next_logits < threshold, float("-inf"))

            # Top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(
                    next_logits, descending=True)
                cum_probs = torch.cumsum(
                    F.softmax(sorted_logits, dim=-1), dim=-1)
                remove    = cum_probs - F.softmax(sorted_logits, dim=-1) > top_p
                remove[:, 0] = False   # always keep the top token
                indices_to_remove = remove.scatter(1, sorted_idx, remove)
                next_logits = next_logits.masked_fill(
                    indices_to_remove, float("-inf"))

            probs      = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            generated  = torch.cat([generated, next_token], dim=1)

            if eos_token_id is not None and next_token.item() == eos_token_id:
                break

        return generated

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
