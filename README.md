# Domain-Specific Transformer for Question Answering
## Deep Learning – Spring 2026 – Assignment 4

---

## Requirements

```bash
pip install -r requirements.txt
python -m nltk.downloader punkt
```

GPU: NVIDIA RTX 4050 (CUDA 11.8+) recommended.  
Python ≥ 3.9 required.

---

## Dataset

Place the Kaggle Stack Overflow dump files at:

```
data/
  Questions.csv     (latin1 encoding)
  Answers.csv       (latin1 encoding)
  Tags.csv          (not used in training)
```

Do **not** include the dataset in your submission ZIP.

---

## Project Structure

```
FirstName_RollNumber_04/
├── main.py              ← Training entry point (all config at top)
├── train.py             ← Trainer class (loops, checkpointing, plots)
├── model.py             ← TransformerLM built from scratch
├── data_utils.py        ← Preprocessing, dataset, tokenizer, dataloader
├── test_eval.py         ← Interactive inference (no re-training needed)
├── rollNumber_04_task1.py          ← All code combined (required by assignment)
├── rollNumber_04_allCode.py        ← All code combined (required by assignment)
├── requirements.txt
├── README.md
├── data/                ← (not submitted) put CSVs here
└── outputs/             ← checkpoints, graphs, history.json
```

---

## Training

Edit `CONFIG` at the top of `main.py` to adjust hyperparameters, then:

```bash
# Default run (uses paths in CONFIG)
python main.py

# Override paths and sample size via CLI
python main.py --questions data/Questions.csv \
               --answers   data/Answers.csv   \
               --sample_size 5000             \
               --epochs 8                     \
               --batch_size 16
```

Key CONFIG options:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `sample_size` | 8000 | Rows loaded before merging (reduce for low VRAM) |
| `batch_size` | 16 | Reduce to 8 if OOM on 6 GB VRAM |
| `max_len` | 256 | Max token sequence length |
| `epochs` | 8 | Max training epochs (early stopping may trigger earlier) |
| `d_model` | 256 | Transformer hidden dimension |
| `num_layers` | 4 | Number of transformer blocks |
| `es_patience` | 3 | Early stopping patience |

Outputs are saved to `outputs/`:
- `best_model.pt` – best checkpoint (lowest validation loss)
- `last_model.pt` – checkpoint after last epoch
- `history.json` – per-epoch metrics
- `loss_curves.png`, `ppl.png`, `bleu.png` – training graphs

---

## Inference (no re-training)

```bash
python test_eval.py

# Override model path or generation parameters
python test_eval.py --model_path outputs/best_model.pt \
                    --top_k 40 --top_p 0.92 --temperature 0.8
```

You will be prompted interactively:
```
Question title : How do I reverse a list in Python?
Description    : I have a list and want to reverse it in place.

[Generating answer…]
Answer:
  you can use list .reverse ...
```

Generation parameters (in `INFER_CONFIG` at top of `test_eval.py`):

| Parameter | Default | Effect |
|-----------|---------|--------|
| `temperature` | 0.8 | < 1 = sharper, > 1 = more random |
| `top_k` | 50 | Keep only top-k logits per step |
| `top_p` | 0.92 | Nucleus sampling threshold |
| `max_new_tokens` | 150 | Max answer length in tokens |

---

## Notes

- On RTX 4050 (6 GB VRAM): use `sample_size=5000`, `batch_size=16`, `max_len=256`.
- Training uses mixed-precision (fp16) automatically when a CUDA GPU is detected.
- EarlyStopping will terminate training if validation loss stagnates for 3 epochs.
- The model uses weight-tying between input embeddings and output projection.
