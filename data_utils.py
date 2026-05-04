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
