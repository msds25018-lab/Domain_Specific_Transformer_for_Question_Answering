# acts as an inferencee point, running this pops a terminal which asks title and description of prompt
# which then generates a result


from model import TransformerLM


import os
import sys
import argparse
import torch


INFER_CONFIG = {
    "model_path":      "outputs/best_model.pt",
    "max_new_tokens":  150,
    "temperature":     0.6,      # uses ---- [ adjusted_logit = raw_logit / temperature ] , 
                                 # for probabilites of next word for no raw output
    
    "top_k":           40,
    "top_p":           0.90,
    
    "max_prompt_len":  128,
}


# parser
def parse_args():
    parser = argparse.ArgumentParser(description=" Inference")
    
    parser.add_argument("--model_path",     default=None)
    parser.add_argument("--max_new_tokens", type=int,   default=None)
    parser.add_argument("--temperature",    type=float, default=None)
    parser.add_argument("--top_k",          type=int,   default=None)
    parser.add_argument("--top_p",          type=float, default=None)
    parser.add_argument("--max_prompt_len", type=int,   default=None)
    
    return parser.parse_args()



def load_checkpoint(checkpoint_path: str, device: str): #uses the best checkpoint
    
    if not os.path.isfile(checkpoint_path):
        print(f"[test_eval]checkpoint not found at '{checkpoint_path}'")
        
        print("  try running the file main.py  first to train and save the model")
        
        sys.exit(1)

    print(f"[test_eval] Loading checkpoint: {checkpoint_path}")
    
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    
    cfg = ckpt["model_config"]   # used from model.py or main.py depending on user interference
    
    print(f"[test_eval] architecture config in inference:")
    
    for k, v in cfg.items():
        print(f"  {k:<16s}: {v}")

    
    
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

    model.load_state_dict(ckpt["model_state_dict"]) # state dictionarry used by inference
    model.eval()

    tokenizer = ckpt["tokenizer"]
    
    params    = sum(p.numel() for p in model.parameters())
    
    print(f"[test_eval] Model loaded. Params: {params:,} | " f"Vocab: {cfg['vocab_size']:,}\n")
    return model, tokenizer



def build_prompt( # input prompt is built for proper inference during runtime
                 # as mentioned in the files before, the answer text and question text is serprated,
                 # what this does is make the question text, and everything afte the seperator is formed by the model as output
    title:          str,
    body:           str,
    tokenizer,
    max_prompt_len: int,
) -> torch.Tensor:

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



def extract_answer( # decoding only
    generated_ids: torch.Tensor,
    prompt_len:    int,
    tokenizer,
) -> str:
    
    from data_utils import START_TOKEN, END_TOKEN

    new_ids = generated_ids[0, prompt_len:].tolist()

    if not new_ids:
        return "(model generated 0 tokens — try increasing max_new_tokens)"

    # trucnates at the end of sentence token
    eos_id = tokenizer.eos_token_id
    if eos_id is not None and eos_id in new_ids:
        new_ids = new_ids[: new_ids.index(eos_id)]

    if not new_ids:
        return ("(model generated EOS immediately — question may be too vague)\n"
                "  → Add more detail in the description field")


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
        return ("try a different propmt input style")

    # Decode the filtered ids
    answer = tokenizer.decode(filtered, skip_special_tokens=False).strip()

    # this replaces any weird answers with soemthing readable
    answer = answer.replace("[code]", "[code snippet]")

    return answer if answer else "(no readable answer generated)"



def run_interactive(model, tokenizer, device: str, cfg: dict): # an interactive loop of question and asnwering
    
    print("=" * 65)
    print("  Inference")
    print("  Type your question below.")
    print("=" * 65)

    while True:
        print("\n" + "─" * 65)
        
        title = input(" Title  : ").strip()

        if not title or title.lower() in ("quit", "exit", "q"):
            print("Exiting")
            break

        body = input("Description     : ").strip()

        # Build prompt
        prompt_ids = build_prompt(
            title, body, tokenizer, cfg["max_prompt_len"]
        ).to(device)
        prompt_len = prompt_ids.shape[1]

        print("\n generating answering  … please wait ")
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
            print(f"[errot during generation] {e}")
            continue

        answer = extract_answer(generated, prompt_len, tokenizer)
        
        print(f"\nAnswer:\n  {answer}")



def main(): # entry point into the inference
    args = parse_args()

    if args.model_path:                     INFER_CONFIG["model_path"]      = args.model_path
    if args.max_new_tokens is not None:     INFER_CONFIG["max_new_tokens"]  = args.max_new_tokens
    if args.temperature    is not None:     INFER_CONFIG["temperature"]     = args.temperature
    if args.top_k          is not None:     INFER_CONFIG["top_k"]           = args.top_k
    if args.top_p          is not None:     INFER_CONFIG["top_p"]           = args.top_p
    if args.max_prompt_len is not None:     INFER_CONFIG["max_prompt_len"]  = args.max_prompt_len

    device = "cuda" if torch.cuda.is_available() else "cpu" # device detection
    
    print(f"[test_eval] Device: {device}")
    
    if device == "cuda":
        print(f"[test_eval] GPU: {torch.cuda.get_device_name(0)}")

    print(f"\n[test_eval]  settings:")
    
    for k, v in INFER_CONFIG.items():
        
        if k != "model_path":
            print(f"  {k:<20s}: {v}")  # padding for lining up text
    print()

    model, tokenizer = load_checkpoint(INFER_CONFIG["model_path"], device)
    
    run_interactive(model, tokenizer, device, INFER_CONFIG) # runs the whole inference sequence


if __name__ == "__main__":
    main()
