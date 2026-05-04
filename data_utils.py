"""
data_utils.py

Responsibilities:
 - Read the raw CSV files (Questions.csv, Answers.csv, Tags.csv).
 - Map answers to questions using ParentId.
 - Clean HTML and code blocks from question/answer bodies.
 - Replace or wrap code blocks with [code] tokens (configurable).
 - Create a sampled dataset and split into train/val/test.
 - Provide a tokenizer wrapper and a PyTorch Dataset class.

Why these steps:
 - StackOverflow posts contain HTML and code; cleaning reduces noise while preserving
   the signal that code exists (via [code] tokens).
 - Splitting by question Id prevents leakage (answers to same question in train/test).
 - Tokenizer must be consistent across training and inference.
"""

import os
import csv
import json
import random
import html
from bs4 import BeautifulSoup
from collections import defaultdict
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

# -------------------------
# Data cleaning utilities
# -------------------------
def strip_html_keep_code(html_text, preserve_code=True):
    """
    Remove HTML tags but preserve code blocks in a controlled way.
    If preserve_code is True, code blocks inside <pre><code>...</code></pre> are
    replaced with a token [code] ... [/code] (keeps code content).
    If preserve_code is False, code blocks are replaced with a single [code] token.
    """
    if html_text is None:
        return ""
    # Unescape HTML entities first
    text = html.unescape(html_text)
    soup = BeautifulSoup(text, "html.parser")

    # Extract code blocks
    code_blocks = []
    for pre in soup.find_all("pre"):
        code = pre.get_text()
        code_blocks.append(code)
        if preserve_code:
            placeholder = f" [code] {code} [/code] "
        else:
            placeholder = " [code] "
        pre.replace_with(placeholder)

    # Remove remaining tags but keep text
    cleaned = soup.get_text(separator=" ")
    # Normalize whitespace
    cleaned = " ".join(cleaned.split())
    return cleaned

# -------------------------
# Mapping answers to questions
# -------------------------
def load_csvs(data_dir):
    """
    Read Questions.csv, Answers.csv, Tags.csv (latin1 encoding).
    Return lists/dicts for further processing.
    """
    q_path = os.path.join(data_dir, "Questions.csv")
    a_path = os.path.join(data_dir, "Answers.csv")
    t_path = os.path.join(data_dir, "Tags.csv")

    questions = {}
    with open(q_path, encoding="latin1", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            qid = row.get("Id")
            if not qid:
                continue
            questions[qid] = {
                "Id": qid,
                "OwnerUserId": row.get("OwnerUserId"),
                "CreationDate": row.get("CreationDate"),
                "Score": row.get("Score"),
                "Title": row.get("Title") or "",
                "Body": row.get("Body") or ""
            }

    answers_by_parent = defaultdict(list)
    with open(a_path, encoding="latin1", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            parent = row.get("ParentId")
            if not parent:
                continue
            answers_by_parent[parent].append({
                "Id": row.get("Id"),
                "OwnerUserId": row.get("OwnerUserId"),
                "CreationDate": row.get("CreationDate"),
                "Score": int(row.get("Score") or 0),
                "Body": row.get("Body") or ""
            })

    tags = defaultdict(list)
    if os.path.exists(t_path):
        with open(t_path, encoding="latin1", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                qid = row.get("Id")
                tag = row.get("Tag")
                if qid and tag:
                    tags[qid].append(tag)

    return questions, answers_by_parent, tags

def choose_answer_for_question(answers):
    """
    Choose a single answer for a question. Strategy:
    - Prefer highest score (simple heuristic).
    - If multiple, pick the first highest.
    """
    if not answers:
        return None
    answers_sorted = sorted(answers, key=lambda x: x["Score"], reverse=True)
    return answers_sorted[0]

# -------------------------
# Prepare and split data
# -------------------------
def prepare_and_split_data(data_dir, out_dir, sample_size=10000, seed=42, preserve_code=False):
    """
    Main preprocessing pipeline:
     - Load CSVs
     - Map answers to questions
     - Clean text (lowercase, strip HTML, handle code)
     - Sample a subset (sample_size)
     - Split into train/val/test (80/10/10)
     - Save JSONL files for each split and return their paths
    """
    random.seed(seed)
    questions, answers_by_parent, tags = load_csvs(data_dir)

    pairs = []
    for qid, q in questions.items():
        answers = answers_by_parent.get(qid, [])
        if not answers:
            continue
        chosen = choose_answer_for_question(answers)
        if not chosen:
            continue
        # Combine title and body
        title = q.get("Title", "")
        body = q.get("Body", "")
        # Clean both
        q_text = (title + "\n\n" + body).lower()
        a_text = chosen.get("Body", "").lower()
        q_clean = strip_html_keep_code(q_text, preserve_code=preserve_code)
        a_clean = strip_html_keep_code(a_text, preserve_code=preserve_code)
        # Wrap with custom tokens as required by assignment
        # Replace <yourname_Rollnumber> with a placeholder; user should replace before submission
        start_token = "<yourname_Rollnumber>"
        end_token = "</yourname_Rollnumber>"
        input_seq = f"{start_token} {q_clean} {end_token}"
        target_seq = f"{start_token} {a_clean} {end_token}"
        pairs.append({"id": qid, "input": input_seq, "target": target_seq, "tags": tags.get(qid, [])})

    # Shuffle and sample
    random.shuffle(pairs)
    if sample_size and sample_size < len(pairs):
        pairs = pairs[:sample_size]

    n = len(pairs)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)
    train = pairs[:n_train]
    val = pairs[n_train:n_train + n_val]
    test = pairs[n_train + n_val:]

    # Save JSONL
    def save_jsonl(lst, path):
        with open(path, "w", encoding="utf-8") as f:
            for item in lst:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    ensure_dir(out_dir)
    train_path = os.path.join(out_dir, "train.jsonl")
    val_path = os.path.join(out_dir, "val.jsonl")
    test_path = os.path.join(out_dir, "test.jsonl")
    save_jsonl(train, train_path)
    save_jsonl(val, val_path)
    save_jsonl(test, test_path)
    return train_path, val_path, test_path

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

# -------------------------
# Tokenizer wrapper
# -------------------------
def get_tokenizer(save_dir, model_name="distilgpt2", max_length=256):
    """
    Return a tokenizer. We use a small pretrained tokenizer (distilgpt2) for convenience.
    The assignment allows any tokenizer as long as it's consistent between training and inference.
    Save tokenizer files to save_dir for reproducibility.
    """
    ensure_dir(save_dir)
    # Use HuggingFace AutoTokenizer for a robust tokenizer that handles punctuation and code tokens reasonably.
    tokenizer = AutoTokenizer.from_pretrained("distilgpt2", use_fast=True)
    # Ensure special tokens exist
    special_tokens = {
        "pad_token": "<pad>",
        "bos_token": "<bos>",
        "eos_token": "</yourname_Rollnumber>",  # reuse end token as eos
        "additional_special_tokens": ["<yourname_Rollnumber>", "[code]", "[/code]"]
    }
    tokenizer.add_special_tokens(special_tokens)
    tokenizer.model_max_length = max_length
    tokenizer.save_pretrained(save_dir)
    return tokenizer

# -------------------------
# PyTorch Dataset
# -------------------------
class StackOverflowDataset(Dataset):
    """
    PyTorch Dataset that reads JSONL files created by prepare_and_split_data.
    Returns tokenized input_ids, attention_mask, and labels (target token ids).
    Labels are not shifted here; training loop will handle shifting or use CrossEntropy with appropriate alignment.
    """
    def __init__(self, jsonl_path, tokenizer, max_len=256):
        self.samples = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                self.samples.append(json.loads(line))
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        input_text = item["input"]
        target_text = item["target"]
        # Tokenize input and target separately
        enc_in = self.tokenizer.encode_plus(
            input_text,
            truncation=True,
            max_length=self.max_len,
            padding=False,
            return_tensors=None
        )
        enc_tgt = self.tokenizer.encode_plus(
            target_text,
            truncation=True,
            max_length=self.max_len,
            padding=False,
            return_tensors=None
        )
        return {
            "input_ids": enc_in["input_ids"],
            "attention_mask": enc_in.get("attention_mask", [1] * len(enc_in["input_ids"])),
            "labels": enc_tgt["input_ids"]
        }

def collate_fn(batch, pad_token_id=0):
    """
    Collate function to pad input_ids and labels to the max length in the batch.
    Returns tensors: input_ids, attention_mask, labels (padded with pad_token_id).
    """
    input_ids = [torch.tensor(x["input_ids"], dtype=torch.long) for x in batch]
    attention_masks = [torch.tensor(x["attention_mask"], dtype=torch.long) for x in batch]
    labels = [torch.tensor(x["labels"], dtype=torch.long) for x in batch]

    input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=pad_token_id)
    attention_masks = torch.nn.utils.rnn.pad_sequence(attention_masks, batch_first=True, padding_value=0)
    labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)  # -100 for ignore_index

    return {
        "input_ids": input_ids,
        "attention_mask": attention_masks,
        "labels": labels
    }

# -------------------------
# Utility to create DataLoader
# -------------------------
def get_dataloader(dataset, batch_size=8, shuffle=True):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
