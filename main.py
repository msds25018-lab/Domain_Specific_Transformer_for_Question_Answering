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
    "questions_path": "Questions.csv",
    "answers_path":   "Answers.csv",
    "tags_path":      "Tags.csv",      # used to keep only Python questions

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
