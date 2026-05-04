"""
main.py

Entry point for the assignment pipeline. This script orchestrates:
 - data loading and preprocessing
 - tokenizer creation / loading
 - dataset and dataloader creation
 - model instantiation
 - training and validation
 - saving best checkpoints
 - interactive evaluation (generation)

Usage (example):
    python main.py --data_dir /path/to/dataset --output_dir ./output --mode train
    python main.py --data_dir /path/to/dataset --output_dir ./output --mode eval

Notes:
 - The dataset expected: Questions.csv, Answers.csv, Tags.csv (latin1 encoding).
 - This file keeps only orchestration logic and CLI; heavy logic is in other modules.
"""

import argparse
import os
import json
import torch
from data_utils import prepare_and_split_data, StackOverflowDataset, get_tokenizer
from model import SmallTransformer
from train import Trainer
from test_eval import interactive_generate

def parse_args():
    parser = argparse.ArgumentParser(description="Transformer QA pipeline")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to folder containing Questions.csv, Answers.csv, Tags.csv")
    parser.add_argument("--output_dir", type=str, default="./output", help="Where to save models, logs, graphs")
    parser.add_argument("--mode", type=str, choices=["train", "eval", "all"], default="train", help="Run mode")
    parser.add_argument("--sample_size", type=int, default=10000, help="Number of Q-A pairs to sample for training (adjust to GPU)")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu; default auto-detect")
    parser.add_argument("--max_len", type=int, default=256, help="Max token length for inputs and outputs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size (per GPU)")
    parser.add_argument("--epochs", type=int, default=8, help="Number of epochs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ensure_dir(args.output_dir)

    # Step 1: Prepare data (cleaning, mapping answers to questions, sampling, splitting)
    # prepare_and_split_data returns file paths to cleaned train/val/test JSONL files
    print("Preparing and splitting data...")
    train_path, val_path, test_path = prepare_and_split_data(
        data_dir=args.data_dir,
        out_dir=args.output_dir,
        sample_size=args.sample_size,
        seed=args.seed
    )
    print(f"Train: {train_path}\nVal: {val_path}\nTest: {test_path}")

    # Step 2: Tokenizer
    print("Loading tokenizer...")
    tokenizer = get_tokenizer(save_dir=os.path.join(args.output_dir, "tokenizer"), max_length=args.max_len)

    # Step 3: Datasets and DataLoaders
    print("Creating datasets...")
    train_ds = StackOverflowDataset(train_path, tokenizer, max_len=args.max_len)
    val_ds = StackOverflowDataset(val_path, tokenizer, max_len=args.max_len)
    test_ds = StackOverflowDataset(test_path, tokenizer, max_len=args.max_len)

    # Step 4: Model
    print("Instantiating model...")
    model = SmallTransformer(
        vocab_size=tokenizer.vocab_size,
        d_model=256,
        n_heads=4,
        num_layers=4,
        d_ff=1024,
        max_len=args.max_len,
        dropout=0.1
    ).to(device)

    # Step 5: Trainer
    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        val_dataset=val_ds,
        test_dataset=test_ds,
        output_dir=args.output_dir,
        device=device,
        batch_size=args.batch_size,
        epochs=args.epochs,
        max_len=args.max_len,
        seed=args.seed
    )

    if args.mode in ("train", "all"):
        trainer.train()

    if args.mode in ("eval", "all"):
        # interactive generation: user can type a question and get an answer
        interactive_generate(
            model_path=os.path.join(args.output_dir, "best_model.pt"),
            tokenizer=tokenizer,
            device=device,
            max_len=args.max_len
        )

if __name__ == "__main__":
    main()
