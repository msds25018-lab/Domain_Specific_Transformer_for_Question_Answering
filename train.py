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
