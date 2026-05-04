# rollNumber_04_allCode.py — all modules combined
-e 

# ══ SOURCE: data_utils.py ══
"""
data_utils.py

Dataset and DataLoader utilities for Stack Overflow Q&A:
 - Load and merge Questions.csv + Answers.csv + Tags.csv  (all latin1 encoding)
 - Tag filtering: keeps only Python-tagged questions (domain-specific)
 - Text preprocessing: lowercase, HTML removal, code-block token, special-char cleaning
 - Custom sequence tokens <student_rollnumber> / </student_rollnumber>
 - HuggingFace AutoTokenizer with padding/truncation
 - QADataset class (decoder-only: BOS + question + SEP + answer + EOS)
 - collate_fn  (module-level, initialized via init_collator)
 - get_dataloader convenience wrapper

Column expectations (Kaggle SO dump):
  Questions.csv : Id, Title, Body, AcceptedAnswerId, Score, ...
  Answers.csv   : Id, ParentId, Body, Score, ...
  Tags.csv      : Id, Tag   (one row per tag per question)
"""

import os
import re
import torch
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

# ─────────────────────────────────────────────────────────────────────────────
# Module-level tokenizer / collator state (set by init_tokenizer / init_collator)
# ─────────────────────────────────────────────────────────────────────────────
_tokenizer_instance = None
_collator_instance  = None
_MAX_LEN            = 256

# Special boundary tokens — update to your name and roll number
START_TOKEN = "<student_rollnumber>"
END_TOKEN   = "</student_rollnumber>"


# ─────────────────────────────────────────────────────────────────────────────
# 1. Text Preprocessing
# ─────────────────────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Full cleaning pipeline (assignment requirements):
      1. Replace <code>…</code> blocks with [code] token
      2. Strip remaining HTML tags (BeautifulSoup)
      3. Lowercase
      4. Remove unnecessary special characters
      5. Collapse whitespace
    """
    if not isinstance(text, str):
        return ""
    # Replace code blocks BEFORE HTML stripping
    text = re.sub(r"<code>.*?</code>", " [code] ", text, flags=re.DOTALL)
    # Strip remaining HTML
    try:
        text = BeautifulSoup(text, "html.parser").get_text(separator=" ")
    except Exception:
        text = re.sub(r"<[^>]+>", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\[\]\?\.\,\!\:\;\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ─────────────────────────────────────────────────────────────────────────────
# 2. Data Loading & Splitting
# ─────────────────────────────────────────────────────────────────────────────

def load_and_merge(
    questions_path: str,
    answers_path:   str,
    tags_path:      str  = None,
    filter_tag:     str  = "python",
    sample_size:    int  = 8000,
    seed:           int  = 42,
) -> pd.DataFrame:
    """
    Load Questions.csv, Answers.csv, and Tags.csv (all latin1 encoded).

    tags_path / filter_tag:
        Tags.csv is used to keep only questions tagged with `filter_tag`
        (default "python"), making the model domain-specific as the
        assignment requires.  Tags.csv columns: Id (question Id), Tag.

    sample_size:
        Maximum question rows to retain AFTER tag filtering.
        Reduce this if you run out of GPU memory (RTX 4050 = 6 GB VRAM).

    Returns a DataFrame with columns [input_text, target_text].
    """
    print("[data_utils] Loading CSVs …")
    questions = pd.read_csv(questions_path, encoding="latin1")
    answers   = pd.read_csv(answers_path,   encoding="latin1")

    # Normalise column names (strip stray whitespace)
    questions.columns = [c.strip() for c in questions.columns]
    answers.columns   = [c.strip() for c in answers.columns]

    questions.dropna(subset=["Title", "Body"], inplace=True)
    answers.dropna(subset=["Body"],            inplace=True)

    print(f"[data_utils] Loaded {len(questions):,} questions, "
          f"{len(answers):,} answers.")

    # ── Tag filtering — keep only Python-tagged questions ────────────────────
    if tags_path and os.path.isfile(tags_path):
        tags = pd.read_csv(tags_path, encoding="latin1")
        tags.columns = [c.strip() for c in tags.columns]
        # Tags.csv has one row per (question_id, tag) pair
        python_ids = set(
            tags.loc[tags["Tag"].str.lower() == filter_tag.lower(), "Id"])
        before = len(questions)
        questions = questions[
            questions["Id"].isin(python_ids)].reset_index(drop=True)
        print(f"[data_utils] Tag filter '{filter_tag}': "
              f"{before:,} → {len(questions):,} questions kept.")
    elif tags_path:
        print(f"[data_utils] WARNING: tags_path '{tags_path}' not found — "
              "skipping tag filter (all questions used).")
    else:
        print("[data_utils] No tags_path provided — skipping tag filter.")

    # ── Sample AFTER filtering so samples are domain-relevant ────────────────
    if sample_size and len(questions) > sample_size:
        questions = questions.sample(
            n=sample_size, random_state=seed).reset_index(drop=True)
        print(f"[data_utils] Sampled {sample_size:,} questions.")

    # ── Merge with answers ────────────────────────────────────────────────────
    # Prefer AcceptedAnswerId; fall back to highest-scoring answer via ParentId
    if "AcceptedAnswerId" in questions.columns and "Id" in answers.columns:
        ans_lookup          = answers.set_index("Id")["Body"].to_dict()
        questions["answer"] = questions["AcceptedAnswerId"].map(ans_lookup)
        missing             = questions["answer"].isna()
        if missing.any() and "ParentId" in answers.columns:
            if "Score" in answers.columns:
                best = (answers.sort_values("Score", ascending=False)
                               .drop_duplicates("ParentId")
                               .set_index("ParentId")["Body"])
            else:
                best = (answers.drop_duplicates("ParentId")
                               .set_index("ParentId")["Body"])
            questions.loc[missing, "answer"] = (
                questions.loc[missing, "Id"].map(best))
    else:
        if "Score" in answers.columns:
            best = (answers.sort_values("Score", ascending=False)
                           .drop_duplicates("ParentId")
                           .set_index("ParentId")["Body"])
        else:
            best = (answers.drop_duplicates("ParentId")
                           .set_index("ParentId")["Body"])
        questions["answer"] = questions["Id"].map(best)

    questions.dropna(subset=["answer"], inplace=True)
    questions.reset_index(drop=True, inplace=True)
    print(f"[data_utils] Final paired dataset: {len(questions):,} samples.")

    # ── Clean text ───────────────────────────────────────────────────────────
    print("[data_utils] Cleaning text …")
    questions["input_text"] = (
        questions["Title"].apply(clean_text)
        + " "
        + questions["Body"].apply(clean_text)
    )
    questions["target_text"] = questions["answer"].apply(clean_text)

    return questions[["input_text", "target_text"]].reset_index(drop=True)


def split_data(
    df:          pd.DataFrame,
    train_ratio: float = 0.80,
    val_ratio:   float = 0.10,
    seed:        int   = 42,
):
    """
    Shuffle and split into train / val / test with no data leakage.
    test split = 1 - train_ratio - val_ratio.
    Returns (train_df, val_df, test_df).
    """
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    n         = len(df)
    train_end = int(n * train_ratio)
    val_end   = int(n * (train_ratio + val_ratio))
    return df[:train_end], df[train_end:val_end], df[val_end:]


# ─────────────────────────────────────────────────────────────────────────────
# 3. Tokenizer
# ─────────────────────────────────────────────────────────────────────────────

def init_tokenizer(
    tokenizer_name: str = "openai-community/openai-gpt",
    max_len:        int = 256,
) -> "AutoTokenizer":
    """
    Load HuggingFace tokenizer, add special tokens, store globally.
    Must be called once before building QADataset or any DataLoader.
    """
    global _tokenizer_instance, _MAX_LEN
    print(f"[data_utils] Loading tokenizer: {tokenizer_name}")
    tok = AutoTokenizer.from_pretrained(tokenizer_name)

    new_special: dict = {}
    if tok.pad_token is None:
        new_special["pad_token"] = "[PAD]"
    if tok.sep_token is None:
        new_special["sep_token"] = "[SEP]"
    if tok.bos_token is None:
        new_special["bos_token"] = "[BOS]"
    if tok.eos_token is None:
        new_special["eos_token"] = "[EOS]"

    additional = [START_TOKEN, END_TOKEN, "[code]"]
    tok.add_special_tokens(
        {**new_special, "additional_special_tokens": additional})

    _tokenizer_instance = tok
    _MAX_LEN            = max_len
    print(f"[data_utils] Vocabulary size: {len(tok):,} | max_len: {max_len}")
    return tok


def get_tokenizer() -> "AutoTokenizer":
    """Return the globally initialised tokenizer (call init_tokenizer first)."""
    if _tokenizer_instance is None:
        raise RuntimeError("Call init_tokenizer() before using the tokenizer.")
    return _tokenizer_instance


# ─────────────────────────────────────────────────────────────────────────────
# 4. Dataset
# ─────────────────────────────────────────────────────────────────────────────

class QADataset(Dataset):
    """
    Decoder-only language-model dataset.

    Each sample is formatted as one string:
        <START> <BOS> question_text [SEP] answer_text <EOS> <END>

    The model trains on next-token prediction over the full sequence.
    At inference time only the question prefix (up to [SEP]) is fed in
    and the model generates the answer autoregressively.
    """

    def __init__(self, df: pd.DataFrame):
        tok = get_tokenizer()
        bos = tok.bos_token or "[BOS]"
        sep = tok.sep_token or "[SEP]"
        eos = tok.eos_token or "[EOS]"

        self.texts = []
        for _, row in df.iterrows():
            text = (
                f"{START_TOKEN} {bos} "
                f"{row['input_text']} "
                f"{sep} "
                f"{row['target_text']} "
                f"{eos} {END_TOKEN}"
            )
            self.texts.append(text)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> str:
        return self.texts[idx]


# ─────────────────────────────────────────────────────────────────────────────
# 5. Collator & DataLoader
# ─────────────────────────────────────────────────────────────────────────────

class _Collator:
    """Tokenises a list of raw strings into padded tensors."""

    def __init__(self, tokenizer, max_len: int):
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __call__(self, batch: list) -> dict:
        enc = self.tokenizer(
            batch,
            max_length     = self.max_len,
            padding        = "max_length",
            truncation     = True,
            return_tensors = "pt",
        )
        input_ids      = enc["input_ids"]       # (B, L)
        attention_mask = enc["attention_mask"]  # (B, L)

        # Labels = input_ids for LM training.
        # Padding positions → -100 so CrossEntropyLoss ignores them.
        labels = input_ids.clone()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "labels":         labels,
        }


def init_collator(tokenizer=None, max_len: int = None) -> "_Collator":
    """
    Initialise the module-level collate_fn.
    Call after init_tokenizer() and before creating any DataLoader.
    """
    global _collator_instance
    tok = tokenizer or get_tokenizer()
    ml  = max_len   or _MAX_LEN
    _collator_instance = _Collator(tok, ml)
    return _collator_instance


def collate_fn(batch: list) -> dict:
    """
    Module-level collate function for DataLoader.
    Delegates to the _Collator set by init_collator().
    """
    if _collator_instance is None:
        raise RuntimeError("Call init_collator() before creating a DataLoader.")
    return _collator_instance(batch)


def get_dataloader(
    dataset:    Dataset,
    batch_size: int,
    shuffle:    bool = False,
) -> DataLoader:
    """Convenience wrapper: DataLoader using the global collate_fn."""
    return DataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = shuffle,
        collate_fn  = collate_fn,
        pin_memory  = True,
        num_workers = 0,  # 0 avoids CUDA multiprocessing issues on Windows
    )
-e 

# ══ SOURCE: model.py ══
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
-e 

# ══ SOURCE: train.py ══
"""
train.py

Training orchestration:
 - DataLoaders creation
 - AdamW optimizer + CosineAnnealingLR scheduler (assignment requirement)
 - Training and validation loops with tqdm progress bars
 - EarlyStopping when validation loss stops improving
 - Checkpointing: best model saved with FULL architecture config
   (so test_eval.py can reconstruct the model without any guessing)
 - Metrics: per-epoch perplexity and BLEU (sampled, greedy)
 - Loss / PPL / BLEU plots saved as PNG files
"""

import os
import json
import math
import time
import torch
import random
import numpy as np
from torch.utils.data import DataLoader
from data_utils import collate_fn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")   # non-interactive backend (no display needed)
import matplotlib.pyplot as plt
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction


# ─────────────────────────────────────────────────────────────────────────────
# Early Stopping
# ─────────────────────────────────────────────────────────────────────────────

class EarlyStopping:
    """
    Stops training when validation loss has not improved by more than
    `min_delta` for `patience` consecutive epochs.
    """

    def __init__(self, patience: int = 3, min_delta: float = 1e-4):
        self.patience  = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter   = 0

    def step(self, val_loss: float) -> bool:
        """Returns True if training should stop."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter   = 0
            return False
        self.counter += 1
        print(f"  [EarlyStopping] No improvement "
              f"{self.counter}/{self.patience} epochs.")
        return self.counter >= self.patience


# ─────────────────────────────────────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────────────────────────────────────

class Trainer:

    def __init__(
        self,
        model,
        tokenizer,
        train_dataset,
        val_dataset,
        test_dataset,
        output_dir:   str,
        device:       str   = "cuda",
        batch_size:   int   = 16,
        epochs:       int   = 8,
        max_len:      int   = 256,
        seed:         int   = 42,
        es_patience:  int   = 3,
        lr:           float = 3e-4,
        weight_decay: float = 1e-2,
    ):
        self.model         = model
        self.tokenizer     = tokenizer
        self.train_dataset = train_dataset
        self.val_dataset   = val_dataset
        self.test_dataset  = test_dataset
        self.output_dir    = output_dir
        self.device        = device
        self.batch_size    = batch_size
        self.epochs        = epochs
        self.max_len       = max_len
        self.seed          = seed
        self.lr            = lr
        self.weight_decay  = weight_decay
        self.best_val_loss = float("inf")
        self.history = {
            "train_loss": [],
            "val_loss":   [],
            "val_ppl":    [],
            "val_bleu":   [],
        }
        os.makedirs(output_dir, exist_ok=True)

        # Reproducibility
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if device.startswith("cuda"):
            torch.cuda.manual_seed_all(seed)

        self.early_stop = EarlyStopping(patience=es_patience)

    # ── DataLoaders ────────────────────────────────────────────────────────

    def _get_dataloaders(self):
        train_loader = DataLoader(
            self.train_dataset, batch_size=self.batch_size,
            shuffle=True,  collate_fn=collate_fn, pin_memory=True,
            num_workers=0)
        val_loader = DataLoader(
            self.val_dataset,   batch_size=self.batch_size,
            shuffle=False, collate_fn=collate_fn, pin_memory=True,
            num_workers=0)
        test_loader = DataLoader(
            self.test_dataset,  batch_size=self.batch_size,
            shuffle=False, collate_fn=collate_fn, pin_memory=True,
            num_workers=0)
        return train_loader, val_loader, test_loader

    # ── Optimizer + Scheduler ──────────────────────────────────────────────

    def _setup_optimizer(self, total_steps: int):
        optimizer = AdamW(
            self.model.parameters(),
            lr=self.lr, weight_decay=self.weight_decay)
        # CosineAnnealingLR decays LR from lr → eta_min over total_steps
        scheduler = CosineAnnealingLR(
            optimizer, T_max=total_steps, eta_min=1e-6)
        return optimizer, scheduler

    # ── Loss & Metrics ─────────────────────────────────────────────────────

    def _compute_loss(
        self,
        logits: torch.Tensor,   # (B, S, V)
        labels: torch.Tensor,   # (B, S)  -100 = ignore
    ) -> torch.Tensor:
        # ── GPT-style next-token prediction ───────────────────────────────
        # At position i the model sees tokens 0..i and must predict token i+1.
        # So we compare logits[:, :-1, :] against labels[:, 1:].
        # Without this shift the model trivially learns to copy the current
        # token (PPL → 1.0) and generate() produces nothing at inference.
        shift_logits = logits[:, :-1, :].contiguous()   # (B, S-1, V)
        shift_labels = labels[:, 1:].contiguous()        # (B, S-1)
        loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100)
        return loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1))

    @staticmethod
    def _perplexity(loss: float) -> float:
        return math.exp(loss) if loss < 100 else float("inf")

    def _compute_bleu(self, loader, num_samples: int = 200) -> float:
        """
        Greedy teacher-forced BLEU on a small sample of `loader`.
        Fast enough to run after every epoch.
        """
        self.model.eval()
        smooth = SmoothingFunction().method1
        refs, hyps, count = [], [], 0

        with torch.no_grad():
            for batch in loader:
                input_ids      = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels         = batch["labels"].to(self.device)
                logits         = self.model(input_ids, attention_mask)
                # Shift to match the corrected next-token loss
                preds          = torch.argmax(logits[:, :-1, :], dim=-1).cpu().tolist()
                lbls           = labels[:, 1:].cpu().tolist()

                pad = self.tokenizer.pad_token_id
                for p, l in zip(preds, lbls):
                    pred_text = self.tokenizer.decode(
                        [t for t in p if t != pad],
                        skip_special_tokens=True)
                    ref_text  = self.tokenizer.decode(
                        [t for t in l if t not in (-100, pad)],
                        skip_special_tokens=True)
                    if not ref_text.strip():
                        continue
                    refs.append([ref_text.split()])
                    hyps.append(pred_text.split())
                    count += 1
                    if count >= num_samples:
                        break
                if count >= num_samples:
                    break

        scores = []
        for r, h in zip(refs, hyps):
            try:
                scores.append(sentence_bleu(r, h, smoothing_function=smooth))
            except Exception:
                scores.append(0.0)
        return sum(scores) / len(scores) if scores else 0.0

    # ── Main Training Loop ─────────────────────────────────────────────────

    def train(self):
        train_loader, val_loader, test_loader = self._get_dataloaders()
        total_steps = len(train_loader) * self.epochs
        optimizer, scheduler = self._setup_optimizer(total_steps)

        # Mixed-precision: RTX 4050 supports fp16 well
        use_amp = self.device.startswith("cuda")
        scaler  = torch.amp.GradScaler("cuda") if use_amp else None

        print(f"\n{'='*65}")
        print(f"  Training  |  device: {self.device}  |  "
              f"epochs: {self.epochs}  |  batch: {self.batch_size}")
        print(f"  Steps/epoch: {len(train_loader)}  |  "
              f"Total steps: {total_steps}")
        print(f"{'='*65}\n")

        for epoch in range(1, self.epochs + 1):
            # ── Train ───────────────────────────────────────────────────────
            self.model.train()
            epoch_loss = 0.0
            t0         = time.time()

            train_bar = tqdm(
                train_loader,
                desc  = f"Epoch {epoch:2d}/{self.epochs} [Train]",
                ncols = 90,
                leave = True,
            )
            for batch in train_bar:
                input_ids      = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels         = batch["labels"].to(self.device)

                optimizer.zero_grad()
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = self.model(input_ids, attention_mask)
                    loss   = self._compute_loss(logits, labels)

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 1.0)
                    optimizer.step()

                scheduler.step()
                epoch_loss += loss.item()

                # Live loss shown in tqdm bar
                train_bar.set_postfix(loss=f"{loss.item():.4f}")

            avg_train_loss = epoch_loss / len(train_loader)

            # ── Validate ─────────────────────────────────────────────────────
            self.model.eval()
            val_loss  = 0.0
            val_bar   = tqdm(
                val_loader,
                desc  = f"Epoch {epoch:2d}/{self.epochs} [Val]  ",
                ncols = 90,
                leave = False,
            )
            with torch.no_grad():
                for batch in val_bar:
                    input_ids      = batch["input_ids"].to(self.device)
                    attention_mask = batch["attention_mask"].to(self.device)
                    labels         = batch["labels"].to(self.device)
                    logits         = self.model(input_ids, attention_mask)
                    v_loss         = self._compute_loss(logits, labels)
                    val_loss      += v_loss.item()
                    val_bar.set_postfix(loss=f"{v_loss.item():.4f}")

            avg_val_loss = val_loss / len(val_loader)
            val_ppl      = self._perplexity(avg_val_loss)
            val_bleu     = self._compute_bleu(val_loader, num_samples=200)
            elapsed      = time.time() - t0

            self.history["train_loss"].append(avg_train_loss)
            self.history["val_loss"].append(avg_val_loss)
            self.history["val_ppl"].append(val_ppl)
            self.history["val_bleu"].append(val_bleu)

            print(
                f"\nEpoch {epoch:2d}/{self.epochs} | "
                f"Train Loss: {avg_train_loss:.4f} | "
                f"Val Loss: {avg_val_loss:.4f} | "
                f"Val PPL: {val_ppl:.2f} | "
                f"Val BLEU: {val_bleu:.4f} | "
                f"Time: {elapsed:.1f}s"
            )

            # ── Checkpoint best model ────────────────────────────────────────
            if avg_val_loss < self.best_val_loss:
                self.best_val_loss = avg_val_loss
                self._save_checkpoint("best_model.pt")
                print("  ✓ Saved best_model.pt")

            self._save_checkpoint("last_model.pt")
            self._save_history()

            # ── Early stopping ───────────────────────────────────────────────
            if self.early_stop.step(avg_val_loss):
                print(f"\n[EarlyStopping] Triggered at epoch {epoch}. "
                      "Stopping training.")
                break

        self._plot_history()
        print(f"\nTraining complete. Best val loss: {self.best_val_loss:.4f}")

    # ── Checkpoint ────────────────────────────────────────────────────────

    def _save_checkpoint(self, name: str):
        """
        Save model weights + tokenizer + full architecture config.
        The model_config dict lets test_eval.py reconstruct the model
        exactly without any guesswork or hardcoded values.
        """
        path = os.path.join(self.output_dir, name)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "model_config":     self.model.config,   # full arch config
                "tokenizer":        self.tokenizer,
                "history":          self.history,
            },
            path,
        )

    def _save_history(self):
        path = os.path.join(self.output_dir, "history.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)

    # ── Plotting ──────────────────────────────────────────────────────────

    def _plot_history(self):
        epochs = list(range(1, len(self.history["train_loss"]) + 1))

        # Loss
        plt.figure(figsize=(10, 4))
        plt.plot(epochs, self.history["train_loss"],
                 marker="o", label="Train Loss")
        plt.plot(epochs, self.history["val_loss"],
                 marker="s", label="Val Loss")
        plt.xlabel("Epoch"); plt.ylabel("Loss")
        plt.title("Training & Validation Loss")
        plt.legend(); plt.grid(True); plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "loss_curves.png"), dpi=150)
        plt.close()

        # Perplexity
        plt.figure(figsize=(10, 4))
        plt.plot(epochs, self.history["val_ppl"],
                 marker="o", color="orange", label="Val Perplexity")
        plt.xlabel("Epoch"); plt.ylabel("Perplexity")
        plt.title("Validation Perplexity")
        plt.legend(); plt.grid(True); plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "ppl.png"), dpi=150)
        plt.close()

        # BLEU
        plt.figure(figsize=(10, 4))
        plt.plot(epochs, self.history["val_bleu"],
                 marker="o", color="green", label="Val BLEU")
        plt.xlabel("Epoch"); plt.ylabel("BLEU")
        plt.title("Validation BLEU Score")
        plt.legend(); plt.grid(True); plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "bleu.png"), dpi=150)
        plt.close()

        print(f"[Trainer] Plots saved → {self.output_dir}/")
-e 

# ══ SOURCE: main.py ══
"""
main.py

Entry point for TRAINING the Domain-Specific Transformer Q&A model.

Workflow:
    python main.py                      # uses paths set in CONFIG below
    python main.py --questions data/Questions.csv \
                   --answers   data/Answers.csv   \
                   --tags      data/Tags.csv       \
                   --sample_size 5000

After training completes:
    - outputs/best_model.pt  (best checkpoint by val loss)
    - outputs/last_model.pt  (checkpoint after last epoch)
    - outputs/history.json   (per-epoch metrics)
    - outputs/loss_curves.png / ppl.png / bleu.png

For INFERENCE (no re-training):
    python test_eval.py
"""

import os
import argparse
import torch

# ═══════════════════════════════════════════════════════════════════════════════
#   CONFIGURATION  — edit these values before running
# ═══════════════════════════════════════════════════════════════════════════════
CONFIG = {

    # ── Dataset paths ──────────────────────────────────────────────────────────
    # Point these at your extracted Kaggle SO dump files.
    "questions_path": "data/Questions.csv",
    "answers_path":   "data/Answers.csv",
    "tags_path":      "data/Tags.csv",      # used to keep only Python questions

    # ── Tag filter ─────────────────────────────────────────────────────────────
    # Only questions with this tag in Tags.csv are kept (domain-specific).
    "filter_tag":     "python",

    # ── Data sampling ──────────────────────────────────────────────────────────
    # Max questions to load AFTER tag filtering.
    # RTX 4050 (6 GB VRAM): 5000-8000 is comfortable at batch_size=16, max_len=256
    # Lower to 2000-3000 if you get OOM errors.
    "sample_size":    8000,

    # ── Train / val / test split ratios ────────────────────────────────────────
    "train_ratio":    0.80,
    "val_ratio":      0.10,   # test = remaining 10 %

    # ── Tokenizer ──────────────────────────────────────────────────────────────
    # "gpt2" is a good alternative — both are BPE tokenizers
    "tokenizer_name": "openai-community/openai-gpt",
    "max_len":        256,    # total tokens per sequence (question + answer)

    # ── Model architecture ─────────────────────────────────────────────────────
    "d_model":        256,    # embedding / hidden dimension
    "nhead":          8,      # attention heads  (d_model % nhead must == 0)
    "num_layers":     4,      # number of transformer decoder blocks
    "d_ff":           512,    # feed-forward inner dim (≥ d_model, typically 2×)
    "dropout":        0.1,

    # ── Training hyper-parameters ──────────────────────────────────────────────
    "batch_size":     16,     # reduce to 8 if GPU runs out of memory
    "epochs":         8,
    "lr":             3e-4,
    "weight_decay":   1e-2,
    "es_patience":    3,      # EarlyStopping: epochs with no val-loss improvement

    # ── Misc ───────────────────────────────────────────────────────────────────
    "seed":           42,
    "output_dir":     "outputs",   # directory for checkpoints + graphs

}
# ═══════════════════════════════════════════════════════════════════════════════


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Domain-Specific Transformer Q&A model")
    parser.add_argument("--questions",    default=None,
                        help="Path to Questions.csv")
    parser.add_argument("--answers",      default=None,
                        help="Path to Answers.csv")
    parser.add_argument("--tags",         default=None,
                        help="Path to Tags.csv (used for Python-tag filtering)")
    parser.add_argument("--filter_tag",   default=None,
                        help="Tag to filter on (default: python)")
    parser.add_argument("--sample_size",  type=int,   default=None)
    parser.add_argument("--epochs",       type=int,   default=None)
    parser.add_argument("--batch_size",   type=int,   default=None)
    parser.add_argument("--max_len",      type=int,   default=None)
    parser.add_argument("--lr",           type=float, default=None)
    parser.add_argument("--d_model",      type=int,   default=None)
    parser.add_argument("--num_layers",   type=int,   default=None)
    parser.add_argument("--output_dir",   default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    # Apply any CLI overrides on top of CONFIG
    if args.questions:              CONFIG["questions_path"] = args.questions
    if args.answers:                CONFIG["answers_path"]   = args.answers
    if args.tags:                   CONFIG["tags_path"]      = args.tags
    if args.filter_tag:             CONFIG["filter_tag"]     = args.filter_tag
    if args.sample_size is not None: CONFIG["sample_size"]   = args.sample_size
    if args.epochs      is not None: CONFIG["epochs"]        = args.epochs
    if args.batch_size  is not None: CONFIG["batch_size"]    = args.batch_size
    if args.max_len     is not None: CONFIG["max_len"]       = args.max_len
    if args.lr          is not None: CONFIG["lr"]            = args.lr
    if args.d_model     is not None: CONFIG["d_model"]       = args.d_model
    if args.num_layers  is not None: CONFIG["num_layers"]    = args.num_layers
    if args.output_dir:             CONFIG["output_dir"]     = args.output_dir

    # ── Device ──────────────────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        name    = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[main] GPU : {name}  ({vram_gb:.1f} GB VRAM)")
    else:
        print("[main] No CUDA GPU detected — training on CPU (slow).")

    print("\n[main] Active configuration:")
    for k, v in CONFIG.items():
        print(f"  {k:<20s}: {v}")
    print()

    # ── Imports ─────────────────────────────────────────────────────────────
    from data_utils import (init_tokenizer, init_collator,
                            load_and_merge, split_data, QADataset)
    from model import TransformerLM
    from train import Trainer

    # ── 1. Load & preprocess data ────────────────────────────────────────────
    df = load_and_merge(
        questions_path = CONFIG["questions_path"],
        answers_path   = CONFIG["answers_path"],
        tags_path      = CONFIG["tags_path"],       # ← Tags.csv for domain filter
        filter_tag     = CONFIG["filter_tag"],
        sample_size    = CONFIG["sample_size"],
        seed           = CONFIG["seed"],
    )

    train_df, val_df, test_df = split_data(
        df,
        train_ratio = CONFIG["train_ratio"],
        val_ratio   = CONFIG["val_ratio"],
        seed        = CONFIG["seed"],
    )
    print(f"[main] Split — train: {len(train_df):,} | "
          f"val: {len(val_df):,} | test: {len(test_df):,}\n")

    # ── 2. Tokenizer ─────────────────────────────────────────────────────────
    tokenizer = init_tokenizer(CONFIG["tokenizer_name"], CONFIG["max_len"])
    init_collator(tokenizer, CONFIG["max_len"])

    # ── 3. Datasets ──────────────────────────────────────────────────────────
    train_ds = QADataset(train_df)
    val_ds   = QADataset(val_df)
    test_ds  = QADataset(test_df)

    # ── 4. Model ─────────────────────────────────────────────────────────────
    model = TransformerLM(
        vocab_size   = len(tokenizer),
        d_model      = CONFIG["d_model"],
        nhead        = CONFIG["nhead"],
        num_layers   = CONFIG["num_layers"],
        d_ff         = CONFIG["d_ff"],
        max_len      = CONFIG["max_len"],
        dropout      = CONFIG["dropout"],
        pad_token_id = tokenizer.pad_token_id,
    ).to(device)

    print(f"[main] Model params: {model.count_parameters():,} "
          f"({model.count_parameters()/1e6:.2f} M)\n")

    # ── 5. Train ─────────────────────────────────────────────────────────────
    trainer = Trainer(
        model         = model,
        tokenizer     = tokenizer,
        train_dataset = train_ds,
        val_dataset   = val_ds,
        test_dataset  = test_ds,
        output_dir    = CONFIG["output_dir"],
        device        = device,
        batch_size    = CONFIG["batch_size"],
        epochs        = CONFIG["epochs"],
        max_len       = CONFIG["max_len"],
        seed          = CONFIG["seed"],
        es_patience   = CONFIG["es_patience"],
        lr            = CONFIG["lr"],
        weight_decay  = CONFIG["weight_decay"],
    )
    trainer.train()

    print(f"\n[main] Done!")
    print(f"  Best checkpoint → {CONFIG['output_dir']}/best_model.pt")
    print(f"  Graphs          → {CONFIG['output_dir']}/")
    print(f"\nRun  python test_eval.py  for interactive inference.")


if __name__ == "__main__":
    main()
-e 

# ══ SOURCE: test_eval.py ══
"""
test_eval.py

Interactive inference — run this AFTER training with main.py.
Loads best_model.pt and lets you type questions and receive generated answers.
NO re-training is needed.

Usage:
    python test_eval.py
    python test_eval.py --model_path outputs/best_model.pt
    python test_eval.py --top_k 40 --top_p 0.92 --temperature 0.7

How it works:
    1. Loads the checkpoint (model weights + architecture config + tokenizer)
    2. Reconstructs TransformerLM exactly using the saved config
    3. Enters an interactive loop:
         - You type a question title (required) and description (optional)
         - The model generates an answer via top-k / top-p sampling
         - Type 'quit' or press Enter on an empty title to exit
"""

import os
import sys
import argparse
import torch

# ─────────────────────────────────────────────────────────────────────────────
#  INFERENCE CONFIG  — edit here or pass as CLI arguments
# ─────────────────────────────────────────────────────────────────────────────
INFER_CONFIG = {
    "model_path":      "outputs/best_model.pt",
    "max_new_tokens":  150,      # max answer tokens to generate
    "temperature":     0.8,      # < 1 = sharper / more focused
    "top_k":           50,       # keep top-k logits (0 = disabled)
    "top_p":           0.92,     # nucleus sampling threshold
    "max_prompt_len":  128,      # max tokens reserved for the question
}
# ─────────────────────────────────────────────────────────────────────────────


def parse_args():
    parser = argparse.ArgumentParser(description="Q&A Interactive Inference")
    parser.add_argument("--model_path",     default=None)
    parser.add_argument("--max_new_tokens", type=int,   default=None)
    parser.add_argument("--temperature",    type=float, default=None)
    parser.add_argument("--top_k",          type=int,   default=None)
    parser.add_argument("--top_p",          type=float, default=None)
    parser.add_argument("--max_prompt_len", type=int,   default=None)
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
#  Load model from checkpoint
# ─────────────────────────────────────────────────────────────────────────────

def load_checkpoint(checkpoint_path: str, device: str):
    """
    Load TransformerLM and tokenizer from a checkpoint saved by Trainer.

    The checkpoint stores model_config (all architecture hyperparameters)
    so the model can be reconstructed exactly — no hardcoded values.

    Returns (model, tokenizer).
    """
    if not os.path.isfile(checkpoint_path):
        print(f"[test_eval] ERROR: checkpoint not found at '{checkpoint_path}'")
        print("  → Run  python main.py  first to train and save the model.")
        sys.exit(1)

    print(f"[test_eval] Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # ── Reconstruct model from saved config ──────────────────────────────────
    cfg = ckpt["model_config"]   # saved by Trainer._save_checkpoint()
    print(f"[test_eval] Architecture config from checkpoint:")
    for k, v in cfg.items():
        print(f"  {k:<16s}: {v}")

    from model import TransformerLM
    model = TransformerLM(
        vocab_size   = cfg["vocab_size"],
        d_model      = cfg["d_model"],
        nhead        = cfg["nhead"],
        num_layers   = cfg["num_layers"],
        d_ff         = cfg["d_ff"],
        max_len      = cfg.get("max_len", 256),
        dropout      = cfg.get("dropout", 0.1),
        pad_token_id = cfg["pad_token_id"],
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tokenizer = ckpt["tokenizer"]
    params    = sum(p.numel() for p in model.parameters())
    print(f"[test_eval] Model loaded. Params: {params:,} | "
          f"Vocab: {cfg['vocab_size']:,}\n")
    return model, tokenizer


# ─────────────────────────────────────────────────────────────────────────────
#  Build prompt tokens from user input
# ─────────────────────────────────────────────────────────────────────────────

def build_prompt(
    title:          str,
    body:           str,
    tokenizer,
    max_prompt_len: int,
) -> torch.Tensor:
    """
    Construct the question prefix the model will condition on:
        <START> <BOS> cleaned_question [SEP]

    The model then generates everything that comes after [SEP].
    """
    from data_utils import clean_text, START_TOKEN

    bos = tokenizer.bos_token or "[BOS]"
    sep = tokenizer.sep_token or "[SEP]"

    question = clean_text(title)
    if body.strip():
        question = question + " " + clean_text(body)

    prompt = f"{START_TOKEN} {bos} {question} {sep}"

    enc = tokenizer(
        prompt,
        max_length     = max_prompt_len,
        truncation     = True,
        return_tensors = "pt",
    )
    return enc["input_ids"]   # (1, prompt_len)


# ─────────────────────────────────────────────────────────────────────────────
#  Extract answer from generated sequence
# ─────────────────────────────────────────────────────────────────────────────

def extract_answer(
    generated_ids: torch.Tensor,
    prompt_len:    int,
    tokenizer,
) -> str:
    """
    Decode only the newly generated tokens (after the prompt).
    Strips EOS and special tokens, returns clean answer text.
    Falls back to raw decode if skip_special_tokens strips everything,
    so you always see what the model produced.
    """
    new_ids = generated_ids[0, prompt_len:].tolist()

    if not new_ids:
        return "(model generated 0 new tokens — prompt may be too long)"

    # Truncate at EOS if present
    eos_id = tokenizer.eos_token_id
    if eos_id is not None and eos_id in new_ids:
        new_ids = new_ids[: new_ids.index(eos_id)]

    # Try clean decode first
    answer = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    if answer:
        return answer

    # Fallback: decode without stripping so you can see what was generated
    raw = tokenizer.decode(new_ids, skip_special_tokens=False).strip()
    if raw:
        return f"[raw tokens] {raw}"

    return "(no readable answer — model may need more training epochs)"


# ─────────────────────────────────────────────────────────────────────────────
#  Interactive loop
# ─────────────────────────────────────────────────────────────────────────────

def run_interactive(model, tokenizer, device: str, cfg: dict):
    print("=" * 65)
    print("  Stack Overflow Q&A — Interactive Inference")
    print("  Type your question below. Enter 'quit' to exit.")
    print("=" * 65)

    while True:
        print("\n" + "─" * 65)
        title = input("Question title  : ").strip()

        if not title or title.lower() in ("quit", "exit", "q"):
            print("Exiting. Goodbye!")
            break

        body = input("Description     : ").strip()

        # Build prompt
        prompt_ids = build_prompt(
            title, body, tokenizer, cfg["max_prompt_len"]
        ).to(device)
        prompt_len = prompt_ids.shape[1]

        print("\n[Generating …]")
        try:
            generated = model.generate(
                input_ids      = prompt_ids,
                max_new_tokens = cfg["max_new_tokens"],
                temperature    = cfg["temperature"],
                top_k          = cfg["top_k"],
                top_p          = cfg["top_p"],
                eos_token_id   = tokenizer.eos_token_id,
            )
        except Exception as e:
            print(f"[ERROR during generation] {e}")
            continue

        answer = extract_answer(generated, prompt_len, tokenizer)
        print(f"\nAnswer:\n  {answer}")


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    if args.model_path:                     INFER_CONFIG["model_path"]      = args.model_path
    if args.max_new_tokens is not None:     INFER_CONFIG["max_new_tokens"]  = args.max_new_tokens
    if args.temperature    is not None:     INFER_CONFIG["temperature"]     = args.temperature
    if args.top_k          is not None:     INFER_CONFIG["top_k"]           = args.top_k
    if args.top_p          is not None:     INFER_CONFIG["top_p"]           = args.top_p
    if args.max_prompt_len is not None:     INFER_CONFIG["max_prompt_len"]  = args.max_prompt_len

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[test_eval] Device: {device}")
    if device == "cuda":
        print(f"[test_eval] GPU: {torch.cuda.get_device_name(0)}")

    print(f"\n[test_eval] Generation settings:")
    for k, v in INFER_CONFIG.items():
        if k != "model_path":
            print(f"  {k:<20s}: {v}")
    print()

    model, tokenizer = load_checkpoint(INFER_CONFIG["model_path"], device)
    run_interactive(model, tokenizer, device, INFER_CONFIG)


if __name__ == "__main__":
    main()
