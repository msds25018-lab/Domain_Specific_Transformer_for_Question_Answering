"""
train.py

Training orchestration:
 - DataLoaders creation
 - Loss, optimizer, scheduler setup
 - Training and validation loops
 - Checkpointing and early stopping
 - Metric computation: perplexity and BLEU (sampled)

Why:
 - Keep training logic modular and reproducible.
 - Save best model by validation loss for later evaluation.
"""

import os
import math
import time
import torch
import random
import numpy as np
from torch.utils.data import DataLoader
from data_utils import collate_fn, get_dataloader
from torch.optim import AdamW
from transformers import get_scheduler
import matplotlib.pyplot as plt
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

class Trainer:
    def __init__(self, model, tokenizer, train_dataset, val_dataset, test_dataset,
                 output_dir, device="cuda", batch_size=8, epochs=8, max_len=256, seed=42):
        self.model = model
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset
        self.output_dir = output_dir
        self.device = device
        self.batch_size = batch_size
        self.epochs = epochs
        self.max_len = max_len
        self.seed = seed
        self.best_val_loss = float("inf")
        self.history = {"train_loss": [], "val_loss": [], "val_ppl": [], "val_bleu": []}
        os.makedirs(self.output_dir, exist_ok=True)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if device.startswith("cuda"):
            torch.cuda.manual_seed_all(seed)

    def _get_dataloaders(self):
        train_loader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, collate_fn=collate_fn)
        test_loader = DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False, collate_fn=collate_fn)
        return train_loader, val_loader, test_loader

    def _setup_optimizer(self, total_steps):
        optimizer = AdamW(self.model.parameters(), lr=3e-4, weight_decay=1e-2)
        # use transformers.get_scheduler to create a linear warmup + decay schedule
        scheduler = get_scheduler(
            name="linear",
            optimizer=optimizer,
            num_warmup_steps=200,
            num_training_steps=total_steps
        )
        return optimizer, scheduler


    def _compute_loss(self, logits, labels):
        """
        logits: (batch, seq_len, vocab)
        labels: (batch, seq_len) with -100 for padding positions
        """
        vocab_size = logits.size(-1)
        loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100)
        loss = loss_fct(logits.view(-1, vocab_size), labels.view(-1))
        return loss

    def _perplexity(self, loss):
        return math.exp(loss) if loss < 100 else float("inf")

    def _compute_bleu_on_loader(self, loader, num_samples=200):
        """
        Compute BLEU on a small sample from loader for quick validation.
        Uses greedy decoding for speed.
        """
        self.model.eval()
        refs = []
        hyps = []
        smooth = SmoothingFunction().method1
        count = 0
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                # Greedy generation: feed input and take argmax on logits
                logits = self.model(input_ids, attention_mask)
                preds = torch.argmax(logits, dim=-1).cpu().tolist()
                labels_cpu = labels.cpu().tolist()
                for p, l in zip(preds, labels_cpu):
                    # Convert token ids to text
                    # Remove padding and special tokens
                    pred_text = self.tokenizer.decode([tid for tid in p if tid != self.tokenizer.pad_token_id], skip_special_tokens=True)
                    ref_text = self.tokenizer.decode([tid for tid in l if tid != -100 and tid != self.tokenizer.pad_token_id], skip_special_tokens=True)
                    if len(ref_text.strip()) == 0:
                        continue
                    refs.append([ref_text.split()])
                    hyps.append(pred_text.split())
                    count += 1
                    if count >= num_samples:
                        break
                if count >= num_samples:
                    break
        # Compute average BLEU (sentence-level)
        scores = []
        for r, h in zip(refs, hyps):
            try:
                score = sentence_bleu(r, h, smoothing_function=smooth)
            except Exception:
                score = 0.0
            scores.append(score)
        avg_bleu = sum(scores) / len(scores) if scores else 0.0
        return avg_bleu

    def train(self):
        train_loader, val_loader, test_loader = self._get_dataloaders()
        total_steps = len(train_loader) * self.epochs
        optimizer, scheduler = self._setup_optimizer(total_steps)
        scaler = torch.cuda.amp.GradScaler() if self.device.startswith("cuda") else None

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            epoch_loss = 0.0
            start_time = time.time()
            for batch in train_loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=(scaler is not None)):
                    logits = self.model(input_ids, attention_mask)
                    loss = self._compute_loss(logits, labels)

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()

                scheduler.step()
                epoch_loss += loss.item()

            avg_train_loss = epoch_loss / len(train_loader)
            # Validation
            self.model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch["input_ids"].to(self.device)
                    attention_mask = batch["attention_mask"].to(self.device)
                    labels = batch["labels"].to(self.device)
                    logits = self.model(input_ids, attention_mask)
                    loss = self._compute_loss(logits, labels)
                    val_loss += loss.item()
            avg_val_loss = val_loss / len(val_loader)
            val_ppl = self._perplexity(avg_val_loss)
            # Compute BLEU on small sample
            val_bleu = self._compute_bleu_on_loader(val_loader, num_samples=200)

            self.history["train_loss"].append(avg_train_loss)
            self.history["val_loss"].append(avg_val_loss)
            self.history["val_ppl"].append(val_ppl)
            self.history["val_bleu"].append(val_bleu)

            epoch_time = time.time() - start_time
            print(f"Epoch {epoch}/{self.epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val PPL: {val_ppl:.2f} | Val BLEU: {val_bleu:.4f} | Time: {epoch_time:.1f}s")

            # Checkpoint
            if avg_val_loss < self.best_val_loss:
                self.best_val_loss = avg_val_loss
                self._save_checkpoint("best_model.pt")
                print("Saved best model.")

            # Save last checkpoint and history
            self._save_checkpoint("last_model.pt")
            self._save_history()

        # After training, plot curves
        self._plot_history()

    def _save_checkpoint(self, name):
        path = os.path.join(self.output_dir, name)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "tokenizer": self.tokenizer,
            "history": self.history
        }, path)

    def _save_history(self):
        path = os.path.join(self.output_dir, "history.json")
        with open(path, "w", encoding="utf-8") as f:
            json = {
                "train_loss": self.history["train_loss"],
                "val_loss": self.history["val_loss"],
                "val_ppl": self.history["val_ppl"],
                "val_bleu": self.history["val_bleu"]
            }
            f.write(str(json))

    def _plot_history(self):
        # Plot loss and perplexity
        epochs = list(range(1, len(self.history["train_loss"]) + 1))
        plt.figure(figsize=(10, 4))
        plt.plot(epochs, self.history["train_loss"], label="train_loss")
        plt.plot(epochs, self.history["val_loss"], label="val_loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.title("Loss curves")
        plt.savefig(os.path.join(self.output_dir, "loss_curves.png"))
        plt.close()

        plt.figure(figsize=(10, 4))
        plt.plot(epochs, self.history["val_ppl"], label="val_perplexity")
        plt.xlabel("Epoch")
        plt.ylabel("Perplexity")
        plt.legend()
        plt.title("Validation Perplexity")
        plt.savefig(os.path.join(self.output_dir, "ppl.png"))
        plt.close()
