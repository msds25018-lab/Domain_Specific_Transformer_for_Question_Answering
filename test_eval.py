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


INFER_CONFIG = {
    "model_path":      "outputs/best_model.pt",
    "max_new_tokens":  150,
    "temperature":     0.6,      # uses ----  adjusted_logit = raw_logit / temperature , 
                                 # for probabilites of next word for no raw output
    
    "top_k":           40,
    "top_p":           0.90,
    
    "max_prompt_len":  128,
}



def parse_args():
    parser = argparse.ArgumentParser(description="Q&A Interactive Inference")
    parser.add_argument("--model_path",     default=None)
    parser.add_argument("--max_new_tokens", type=int,   default=None)
    parser.add_argument("--temperature",    type=float, default=None)
    parser.add_argument("--top_k",          type=int,   default=None)
    parser.add_argument("--top_p",          type=float, default=None)
    parser.add_argument("--max_prompt_len", type=int,   default=None)
    return parser.parse_args()



def load_checkpoint(checkpoint_path: str, device: str): #uses the ebst checkpoint
    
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

    We do NOT use skip_special_tokens=True because [code] was registered
    as a special token and would be stripped — but it's meaningful content
    ("the answer contains a code snippet here").

    Instead we manually remove only structural tokens (BOS, EOS, SEP, PAD,
    boundary tokens) while keeping [code] in the output.
    """
    from data_utils import START_TOKEN, END_TOKEN

    new_ids = generated_ids[0, prompt_len:].tolist()

    if not new_ids:
        return "(model generated 0 tokens — try increasing max_new_tokens)"

    # Truncate at EOS
    eos_id = tokenizer.eos_token_id
    if eos_id is not None and eos_id in new_ids:
        new_ids = new_ids[: new_ids.index(eos_id)]

    if not new_ids:
        return ("(model generated EOS immediately — question may be too vague)\n"
                "  → Add more detail in the description field")

    # Build set of token ids to remove (structural only, NOT [code])
    strip_strings = {
        START_TOKEN, END_TOKEN,
        tokenizer.bos_token or "[BOS]",
        tokenizer.eos_token or "[EOS]",
        tokenizer.sep_token or "[SEP]",
        tokenizer.pad_token or "[PAD]",
    }
    strip_ids = set()
    for s in strip_strings:
        ids = tokenizer.encode(s, add_special_tokens=False)
        strip_ids.update(ids)

    filtered = [t for t in new_ids if t not in strip_ids]

    if not filtered:
        return ("(model only generated structural tokens — question may be too vague)\n"
                "  → Try a more specific question, e.g. "
                "'how do i sort a list by key in python'")

    # Decode the filtered ids — [code] will appear as literal text
    answer = tokenizer.decode(filtered, skip_special_tokens=False).strip()

    # Replace [code] with a readable note
    answer = answer.replace("[code]", "[code snippet]")

    return answer if answer else "(no readable answer generated)"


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
