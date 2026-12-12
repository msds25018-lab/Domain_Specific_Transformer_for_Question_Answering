# Domain-Specific Transformer for Question Answering

A decoder-only transformer language model, built and trained from scratch in PyTorch, that answers Python programming questions. It is trained on Stack Overflow question and answer pairs filtered to the `python` tag, and generates an answer when given a new question.

Course project, MS Data Science, Information Technology University (ITU), Lahore.

## Approach

**Data.** Stack Overflow data in three CSV files: `Questions.csv`, `Answers.csv` and `Tags.csv` (for example, Kaggle's StackSample dump). The pipeline:

1. Keeps only questions tagged `python`.
2. Samples 50,000 questions (seed 42).
3. Pairs each question with its accepted answer, or the highest-scoring answer when no accepted answer exists.
4. Cleans the text: replaces code blocks with a `[code]` token, strips HTML, lowercases and removes unusual characters.
5. Splits the pairs 80 / 10 / 10 into train, validation and test.

Each example is formatted as one sequence:

```
<start> [BOS] question title + body [SEP] answer [EOS] <end>
```

**Tokenizer.** The GPT-1 tokenizer (`openai-community/openai-gpt`) from Hugging Face, with added padding, separator, start and end tokens and a `[code]` token. Sequences are capped at 256 tokens.

**Model.** A GPT-style decoder written from scratch (no pretrained weights):

| Setting | Value |
|---|---|
| Layers | 6 transformer decoder blocks |
| Hidden size | 384 |
| Attention heads | 8 |
| Feed-forward size | 1024 |
| Dropout | 0.1 |
| Positional encoding | Fixed sinusoidal |
| Other | Pre-layer-norm blocks, causal masking, tied input and output embeddings |

Multi-head self-attention, scaled dot-product attention, the feed-forward layers and positional encoding are all implemented by hand.

**Training.** Next-token prediction with cross-entropy loss. AdamW (learning rate 1e-4, weight decay 0.01), cosine learning-rate decay, gradient clipping at 1.0, mixed-precision training on GPU, batch size 8, up to 25 epochs, with early stopping on validation loss (patience 6). The best checkpoint is saved as `outputs/best_model.pt`.

**Generation.** Given a question, the model generates the answer token by token after the `[SEP]` token, using temperature, top-k and top-p (nucleus) sampling, and stops at the end-of-answer token.

## Evaluation

- **Validation loss and perplexity** after every epoch.
- **BLEU** (sentence-level, with smoothing) on 200 validation examples per epoch, comparing the model's next-token predictions with the reference answers.

Training history is saved to `outputs/history.json`, with plots of the loss curves, perplexity and BLEU in `outputs/`.

## Results

<!--
Fill in from outputs/history.json, then delete these comment markers:

| Metric (best epoch) | Value |
|---|---|
| Validation loss | |
| Validation perplexity | |
| Validation BLEU | |

Optionally add 2-3 example questions with the model's answers.
-->

## Project structure

```
main.py                 Runs the full pipeline: data, tokenizer, model, training (settings in CONFIG)
data_utils.py           Loading, Python-tag filtering, question-answer pairing, cleaning, tokenizer, dataset
model.py                Transformer decoder written from scratch, plus text generation
train.py                Training loop, early stopping, perplexity, BLEU, checkpoints, plots
test_eval.py            Loads the best checkpoint and answers questions interactively
msds25018_allcode.py    All of the code above in one file
```

## How to run

**1. Install the packages**

```
pip install -r requirements.txt
```

**2. Add the data.** Put `Questions.csv`, `Answers.csv` and `Tags.csv` in the project folder. They are not included in this repository.

**3. Train**

```
python main.py
```

Settings can be changed in the `CONFIG` block of `main.py` or from the command line, for example:

```
python main.py --sample_size 20000 --epochs 10 --batch_size 8
```

A CUDA GPU is strongly recommended. The default sample size of 50,000 was chosen for training on a local GPU.

**4. Ask questions**

```
python test_eval.py
```

This loads `outputs/best_model.pt` and starts an interactive loop where you type a question title and description.

## Tools

Python, PyTorch, Hugging Face Transformers (tokenizer), pandas, NumPy, NLTK (BLEU), BeautifulSoup, Matplotlib
