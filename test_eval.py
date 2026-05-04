"""
test_eval.py

Interactive evaluation and generation utilities.

 - Loads a saved checkpoint (best_model.pt)
 - Accepts a question (title + body) from stdin or function call
 - Preprocesses and tokenizes input using the same tokenizer used in training
 - Generates an answer using top-k / top-p sampling and temperature
 - Prints the generated answer

Why:
 - The assignment requires an interactive script to accept a question and generate an answer.
 - We provide sampling strategies (top-k, top-p) to produce diverse outputs.
"""

import torch
import torch.nn.functional as F
import os
from data_utils import strip_html_keep_code, get_tokenizer

def top_k_top_p_filtering(logits, top_k=0, top_p=0.0, filter_value=-float("Inf")):
    """
    Filter a distribution of logits using top-k and/or nucleus (top-p) filtering
    """
    top_k = min(top_k, logits.size(-1))
    if top_k > 0:
        # Remove all tokens with a probability less than the top-k tokens
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = filter_value

    if top_p > 0.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        # Remove tokens with cumulative probability above top_p
        sorted_indices_to_remove = cumulative_probs > top_p
        # Shift the indices to the right to keep the first token above the threshold
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        logits[indices_to_remove] = filter_value
    return logits

def generate_answer(model, tokenizer, device, input_text, max_len=128, top_k=50, top_p=0.9, temperature=0.8):
    """
    Autoregressive generation loop using sampling.
    - input_text: preprocessed question text (already wrapped with start/end tokens)
    """
    model.eval()
    # Tokenize input
    enc = tokenizer.encode(input_text, return_tensors="pt", truncation=True, max_length=tokenizer.model_max_length)
    input_ids = enc.to(device)
    generated = input_ids
    with torch.no_grad():
        for _ in range(max_len):
            attention_mask = torch.ones_like(generated).to(device)
            logits = model(generated, attention_mask)  # (batch=1, seq_len, vocab)
            next_token_logits = logits[:, -1, :] / max(temperature, 1e-8)
            filtered_logits = top_k_top_p_filtering(next_token_logits.squeeze(0), top_k=top_k, top_p=top_p)
            probs = F.softmax(filtered_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).unsqueeze(0)  # shape (1,1)
            generated = torch.cat((generated, next_token), dim=1)
            # Stop if EOS token produced
            if next_token.item() == tokenizer.eos_token_id:
                break
    output_ids = generated[0].cpu().tolist()
    output_text = tokenizer.decode(output_ids, skip_special_tokens=True)
    return output_text

def interactive_generate(model_path, tokenizer, device="cuda", max_len=128):
    """
    Load model checkpoint and run an interactive loop.
    """
    if not os.path.exists(model_path):
        print(f"Model checkpoint not found at {model_path}. Please train first.")
        return
    checkpoint = torch.load(model_path, map_location=device)
    # The saved checkpoint contains model_state_dict; we assume the model architecture is the same
    # The caller should pass a model instance or we can attempt to reconstruct; for simplicity,
    # we expect the user to pass a model instance in memory. If not, this function will attempt to
    # load the state dict into a model with matching architecture.
    # For interactive usage from main.py, the model is already in memory and trainer saved the state dict.
    # Here we simply prompt the user for input and rely on the model being loaded externally.
    print("Interactive generation. Type your question (title + body). Type 'quit' to exit.")
    while True:
        user_input = input("\nQuestion: ")
        if user_input.strip().lower() in ("quit", "exit"):
            break
        # Basic cleaning similar to training
        cleaned = strip_html_keep_code(user_input.lower(), preserve_code=False)
        start_token = "<yourname_Rollnumber>"
        end_token = "</yourname_Rollnumber>"
        seq = f"{start_token} {cleaned} {end_token}"
        # Load model state into a model instance if needed
        # For simplicity, assume the model object is available in the calling context (main.py).
        # If not, the user should modify this function to reconstruct the model architecture before loading.
        print("Generating answer (this may take a few seconds)...")
        # Attempt to load model into a new instance if checkpoint contains state dict only
        # We will try to infer vocab size from tokenizer
        from model import SmallTransformer
        model = SmallTransformer(vocab_size=tokenizer.vocab_size, d_model=256, n_heads=4, num_layers=4, d_ff=1024, max_len=tokenizer.model_max_length)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        answer = generate_answer(model, tokenizer, device, seq, max_len=max_len, top_k=50, top_p=0.9, temperature=0.8)
        print("\nGenerated Answer:\n", answer)
