"""
model.py

A compact Transformer decoder-like model tailored for autoregressive answer generation.

Design notes:
 - We implement token embeddings + positional embeddings.
 - We implement Multi-Head Attention (scaled dot-product) with causal masking.
 - Each Transformer block: MultiHeadAttention -> Add&Norm -> FeedForward -> Add&Norm.
 - Final linear projection maps hidden states to vocabulary logits.

Why this design:
 - The assignment asks to implement scaled dot-product attention and multi-head attention.
 - We keep the model small (d_model=256, layers=4) to fit an RTX 4050 while still being expressive.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding (classic from "Attention is All You Need").
    Provides deterministic position signals that do not require learning.
    """
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # shape (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x shape: (batch, seq_len, d_model)
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]

class ScaledDotProductAttention(nn.Module):
    """
    Compute attention weights and output using scaled dot-product.
    """
    def __init__(self, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        # q, k, v: (batch, heads, seq_len, head_dim)
        d_k = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)  # (batch, heads, seq, seq)
        if mask is not None:
            # mask shape should be broadcastable to scores
            scores = scores.masked_fill(mask == 0, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        output = torch.matmul(attn, v)  # (batch, heads, seq, head_dim)
        return output, attn

class MultiHeadAttention(nn.Module):
    """
    Multi-head attention module that uses ScaledDotProductAttention.
    """
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.out_linear = nn.Linear(d_model, d_model)
        self.attention = ScaledDotProductAttention(dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def split_heads(self, x):
        # x: (batch, seq_len, d_model) -> (batch, heads, seq_len, head_dim)
        batch_size, seq_len, _ = x.size()
        x = x.view(batch_size, seq_len, self.num_heads, self.head_dim)
        return x.permute(0, 2, 1, 3)

    def combine_heads(self, x):
        # x: (batch, heads, seq_len, head_dim) -> (batch, seq_len, d_model)
        x = x.permute(0, 2, 1, 3).contiguous()
        batch_size, seq_len, _, _ = x.size()
        return x.view(batch_size, seq_len, self.d_model)

    def forward(self, x, mask=None):
        # x: (batch, seq_len, d_model)
        q = self.q_linear(x)
        k = self.k_linear(x)
        v = self.v_linear(x)
        q = self.split_heads(q)
        k = self.split_heads(k)
        v = self.split_heads(v)
        if mask is not None:
            # mask expected shape: (batch, 1, seq_len, seq_len) or (batch, seq_len, seq_len)
            mask = mask.unsqueeze(1) if mask.dim() == 3 else mask
        out, attn = self.attention(q, k, v, mask=mask)
        out = self.combine_heads(out)
        out = self.out_linear(out)
        out = self.dropout(out)
        return out, attn

class FeedForward(nn.Module):
    """
    Position-wise feedforward network.
    """
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)

class TransformerBlock(nn.Module):
    """
    Single Transformer block: MHA -> Add&Norm -> FFN -> Add&Norm
    """
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.mha = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        # Multi-head attention with residual
        attn_out, attn_weights = self.mha(x, mask=mask)
        x = self.norm1(x + attn_out)
        ff_out = self.ff(x)
        x = self.norm2(x + ff_out)
        return x, attn_weights

class SmallTransformer(nn.Module):
    """
    Small autoregressive Transformer model for sequence generation.
    This is a decoder-only style model (self-attention with causal mask).
    """
    def __init__(self, vocab_size, d_model=256, n_heads=4, num_layers=4, d_ff=1024, max_len=512, dropout=0.1):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(num_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _causal_mask(self, seq_len, device):
        # Create a causal mask (1 for allowed, 0 for masked)
        mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.uint8, device=device))
        return mask  # shape (seq_len, seq_len)

    def forward(self, input_ids, attention_mask=None):
        """
        input_ids: (batch, seq_len)
        attention_mask: (batch, seq_len) with 1 for tokens to attend to, 0 for padding
        """
        bsz, seq_len = input_ids.size()
        device = input_ids.device
        x = self.token_emb(input_ids)  # (batch, seq_len, d_model)
        x = self.pos_enc(x)

        # Build causal mask and combine with attention_mask if provided
        causal = self._causal_mask(seq_len, device)  # (seq_len, seq_len)
        # Expand to (batch, seq_len, seq_len)
        causal = causal.unsqueeze(0).expand(bsz, -1, -1)
        if attention_mask is not None:
            # attention_mask: (batch, seq_len) -> (batch, 1, seq_len) for broadcasting
            attn = attention_mask.unsqueeze(1).expand(-1, seq_len, -1)
            combined_mask = causal & attn  # elementwise AND (uint8)
        else:
            combined_mask = causal

        # Convert mask to float (1 -> allowed, 0 -> masked)
        combined_mask = combined_mask.to(dtype=torch.uint8)

        attn_weights = None
        for layer in self.layers:
            x, attn = layer(x, mask=combined_mask)
            attn_weights = attn  # last layer attention (for debugging/visualization)

        x = self.ln_f(x)
        logits = self.head(x)  # (batch, seq_len, vocab_size)
        return logits
