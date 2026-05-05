#data utils.py file code below ----------------------

import os
import re
import warnings
import torch
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

# a fix for a potential html.xml warning ro error during runtime
warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)

#tokenizer variables, if needed to change
_tokenizer_instance = None
_collator_instance  = None
_MAX_LEN            = 256

# name and my roll numebr to amrk the start/end of tokens
START_TOKEN = "<Umar_25018>"
END_TOKEN   = "</Umar_25018>"



def clean_text(text: str) -> str:

    if not isinstance(text, str):
        return ""
    text = re.sub(r"<code>.*?</code>", " [code] ", text, flags=re.DOTALL) # text considered code
    try:
        text = BeautifulSoup(text, "html.parser").get_text(separator=" ")# removes html 
    except Exception:
        text = re.sub(r"<[^>]+>", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\[\]\?\.\,\!\:\;\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text



def load_and_merge( # loads, cleans and then meges
    questions_path: str,
    answers_path:   str,
    tags_path:      str  = None,
    filter_tag:     str  = "python",
    sample_size:    int  = 8000, #overwritten if passed from main.py
    seed:           int  = 42,
) -> pd.DataFrame:
    
    print("[data_utils] Loading CSVs …") # shows the function is being run
    questions = pd.read_csv(questions_path, encoding="latin1")
    answers   = pd.read_csv(answers_path,   encoding="latin1")

    questions.columns = [c.strip() for c in questions.columns] # normalizes columns in Questions.csv
    answers.columns   = [c.strip() for c in answers.columns] #normalizes columns in asnwers.csv

# drops null from both csvs
    questions.dropna(subset=["Title", "Body"], inplace=True) 
    answers.dropna(subset=["Body"],            inplace=True)

    print(f"[data_utils] Loaded {len(questions):,} questions, "
          f"{len(answers):,} answers.")

    if tags_path and os.path.isfile(tags_path):  # uses the tag name from main.py to filter to that domain
        tags = pd.read_csv(tags_path, encoding="latin1")
        tags.columns = [c.strip() for c in tags.columns]
        python_ids = set(
            tags.loc[tags["Tag"].str.lower() == filter_tag.lower(), "Id"])
        before = len(questions)
        questions = questions[
            questions["Id"].isin(python_ids)].reset_index(drop=True)
        print(f"[data_utils] Tag filter '{filter_tag}': " f"{before:,} → {len(questions):,} questions kept.")
        #adds checks below since the trainign is long to rpevent errors during runtime
    elif tags_path:
        print(f"[data_utils] WARNING: tags_path '{tags_path}' not found — " "skipping tag filter (all questions used).")
    else:
        print("[data_utils] No tags_path provided — skipping tag filter.")

    if sample_size and len(questions) > sample_size:
        questions = questions.sample(
            n=sample_size, random_state=seed).reset_index(drop=True)
        print(f"[data_utils] Sampled {sample_size:,} questions.") # ensures domain relevance

    
    # merging with preferred answers through ids
    if "AcceptedAnswerId" in questions.columns and "Id" in answers.columns:
        
        ans_lookup          = answers.set_index("Id")["Body"].to_dict()
        questions["answer"] = questions["AcceptedAnswerId"].map(ans_lookup)
        missing             = questions["answer"].isna()
        
        if missing.any() and "ParentId" in answers.columns:
            if "Score" in answers.columns:
                best = (answers.sort_values("Score", ascending=False).drop_duplicates("ParentId").set_index("ParentId")["Body"])
            else:
                best = (answers.drop_duplicates("ParentId").set_index("ParentId")["Body"])
                questions.loc[missing, "answer"] = (questions.loc[missing, "Id"].map(best))
    else:
        if "Score" in answers.columns:
            best = (answers.sort_values("Score", ascending=False).drop_duplicates("ParentId").set_index("ParentId")["Body"])
        else:
            best = (answers.drop_duplicates("ParentId").set_index("ParentId")["Body"])
        questions["answer"] = questions["Id"].map(best)

    questions.dropna(subset=["answer"], inplace=True)
    questions.reset_index(drop=True, inplace=True)
    
    
    print(f"[data_utils] Final paired dataset: {len(questions):,} samples.")

    # text cleaning sampled
    print("[data_utils] Cleaning text …") # shows whats happening , in thsic ase text being cleaned
    
    questions["input_text"] = (questions["Title"].apply(clean_text) + " "+ questions["Body"].apply(clean_text))
    questions["target_text"] = questions["answer"].apply(clean_text)

    return questions[["input_text", "target_text"]].reset_index(drop=True)


def split_data( #as the name suggests, splits data based on ratios
    df:          pd.DataFrame,
    train_ratio: float = 0.80,
    val_ratio:   float = 0.10,
    seed:        int   = 42,
):
    
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    
    n         = len(df)
    train_end = int(n * train_ratio)
    val_end   = int(n * (train_ratio + val_ratio))
    
    return df[:train_end], df[train_end:val_end], df[val_end:]



def init_tokenizer( #tokenizer initialization
    tokenizer_name: str = "openai-community/openai-gpt",
    max_len:        int = 256,
) -> "AutoTokenizer":
    
    global _tokenizer_instance, _MAX_LEN
    
    print(f"[data_utils] Loading tokenizer: {tokenizer_name}")
    
    tok = AutoTokenizer.from_pretrained(tokenizer_name)

    new_special: dict = {}
    if tok.pad_token is None:
        new_special["pad_token"] = "[PAD]"
    if tok.sep_token is None:
        new_special["sep_token"] = "[SEP]"
    if tok.bos_token is None:
        new_special["bos_token"] = "[BOS]"
    if tok.eos_token is None:
        new_special["eos_token"] = "[EOS]"

    additional = [START_TOKEN, END_TOKEN, "[code]"] #the tokens defined by name and roll number above
    
    tok.add_special_tokens({**new_special, "additional_special_tokens": additional})

    _tokenizer_instance = tok # very unusual and non-standard naming
    _MAX_LEN = max_len
    print(f"[data_utils] Vocabulary size: {len(tok):,} | max_len: {max_len}")
    
    return tok


def get_tokenizer() -> "AutoTokenizer": # tokenizer get
    if _tokenizer_instance is None:
        raise RuntimeError("Call init_tokenizer() before using the tokenizer.")
    return _tokenizer_instance



class QADataset(Dataset): #creating question and answers dataset
    # <start of senetcne><bos> question_text[SEp(seperator,for seperating questions and answer text)] answer_text <eos> <END OF Sentence>
    # samples are fomatted this way ^
    #then trained
    

    def __init__(self, df: pd.DataFrame):
        tok = get_tokenizer()
        bos = tok.bos_token or "[BOS]"
        sep = tok.sep_token or "[SEP]"
        eos = tok.eos_token or "[EOS]"

        self.texts = []
        for _, row in df.iterrows():
            text = (
                f"{START_TOKEN} {bos} "
                f"{row['input_text']} "
                f"{sep} "
                f"{row['target_text']} "
                f"{eos} {END_TOKEN}"
            )
            self.texts.append(text)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> str:
        return self.texts[idx]



class _Collator: #used to make strings into raw tensors
    

    def __init__(self, tokenizer, max_len: int):
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __call__(self, batch: list) -> dict:
        enc = self.tokenizer(
            batch,
            max_length     = self.max_len,
            padding        = "max_length",
            truncation     = True,
            return_tensors = "pt",
        )
        input_ids      = enc["input_ids"]       # (B, L)
        attention_mask = enc["attention_mask"]  # (B, L)

        
        labels = input_ids.clone() # uses labels as the input sds
        labels[labels == self.tokenizer.pad_token_id] = -100 #padding

        return {
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "labels":         labels,
        }


def init_collator(tokenizer=None, max_len: int = None) -> "_Collator":

    global _collator_instance
    tok = tokenizer or get_tokenizer()
    ml  = max_len   or _MAX_LEN
    _collator_instance = _Collator(tok, ml)
    return _collator_instance


def collate_fn(batch: list) -> dict:

    if _collator_instance is None:
        raise RuntimeError("Call init_collator() before creating a DataLoader.")
    return _collator_instance(batch)


def get_dataloader(
    dataset:    Dataset,
    batch_size: int,
    shuffle:    bool = False,
) -> DataLoader:

    return DataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = shuffle,
        collate_fn  = collate_fn, #uses global collate from above function
        pin_memory  = True,
        num_workers = 0,  # 0 avoids CUDA multiprocessing issues on Windows
    )



# model.py code below---------------------------------------------


#architecture involves custom domains epcific decoding transformer
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module): # fixes sin psoitional and encode
    

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe       = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10_000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  #used max length config from main

    def forward(self, x: torch.Tensor) -> torch.Tensor: #feed forward
        """x : (B, S, D)  →  (B, S, D)"""
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x) #dropout, given config in main.py



class ScaledDotProductAttention(nn.Module): #uses attention involving softmax


    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        q:    torch.Tensor,
        k:    torch.Tensor,
        v:    torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        d_k    = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        attn = self.dropout(F.softmax(scores, dim=-1))
        return torch.matmul(attn, v)




class MultiHeadAttention(nn.Module): #attention but multiple heads, concatenation of head outputs accoring to n heads
    

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1): #numebr of heads = nhead
        super().__init__()
        assert d_model % nhead == 0, \
            f"d_model ({d_model}) must be divisible by nhead ({nhead})"
        self.d_k   = d_model // nhead 
        self.nhead = nhead

        self.w_q   = nn.Linear(d_model, d_model, bias=False)
        self.w_k   = nn.Linear(d_model, d_model, bias=False)
        self.w_v   = nn.Linear(d_model, d_model, bias=False)
        self.w_o   = nn.Linear(d_model, d_model)
        self.attn  = ScaledDotProductAttention(dropout)

    def _split_heads(self, t: torch.Tensor) -> torch.Tensor:
        """(B, S, D) → (B, nhead, S, d_k)"""
        B, S, _ = t.shape
        return t.view(B, S, self.nhead, self.d_k).transpose(1, 2)

    def forward(
        self,
        x:    torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:

        B, S, _ = x.shape
        q = self._split_heads(self.w_q(x))   # selefattention caluclations
        k = self._split_heads(self.w_k(x))
        v = self._split_heads(self.w_v(x))

        out = self.attn(q, k, v, mask)        #selfattention calculations
        out = out.transpose(1, 2).contiguous().view(B, S, -1)
        return self.w_o(out)



class FeedForward(nn.Module): #feed forwardfing


    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.fc1     = nn.Linear(d_model, d_ff)
        self.fc2     = nn.Linear(d_ff,    d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dropout(F.relu(self.fc1(x))))



class TransformerBlock(nn.Module): #transformer decoder 


    def __init__(
        self,
        d_model: int,
        nhead:   int,
        d_ff:    int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.ff        = FeedForward(d_model, d_ff, dropout)
        self.norm1     = nn.LayerNorm(d_model)
        self.norm2     = nn.LayerNorm(d_model)
        self.drop      = nn.Dropout(dropout)

    def forward(
        self,
        x:           torch.Tensor,
        causal_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        # self attention + residual
        x = x + self.drop(self.self_attn(self.norm1(x), causal_mask))
        #feed forward + residual
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


#full model architecture
class TransformerLM(nn.Module): #as stated above uses decoder only transformer
    

    def __init__(
        self,
        vocab_size:   int,
        d_model:      int   = 256,
        nhead:        int   = 8,
        num_layers:   int   = 4,
        d_ff:         int   = 512,
        max_len:      int   = 256,
        dropout:      float = 0.1,
        pad_token_id: int   = 0,
    ):
        super().__init__()

        # these are the configs, which can also be changed from main.py
        self.config = {
            "vocab_size":   vocab_size,
            "d_model":      d_model,
            "nhead":        nhead,
            "num_layers":   num_layers,
            "d_ff":         d_ff,
            "max_len":      max_len,
            "dropout":      dropout,
            "pad_token_id": pad_token_id,
        }

        self.d_model      = d_model
        self.pad_token_id = pad_token_id

        self.token_emb   = nn.Embedding(vocab_size, d_model,
                                        padding_idx=pad_token_id)
        self.pos_enc     = PositionalEncoding(d_model, max_len, dropout)
        self.layers      = nn.ModuleList([
            TransformerBlock(d_model, nhead, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.norm        = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, vocab_size, bias=False)

        #projection to improve performance inc ertainc ases
        self.output_proj.weight = self.token_emb.weight

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    @staticmethod # decoration purposes, simple organzier
    def _make_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.tril(
            torch.ones(seq_len, seq_len, device=device)
        ).unsqueeze(0).unsqueeze(0)

    def forward(
        self,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor = None,
    ) -> torch.Tensor: # utilizes input and logits
        
        B, S   = input_ids.shape
        device = input_ids.device

        causal = self._make_causal_mask(S, device)            # (1, 1, S, S)
        if attention_mask is not None:
            pad  = attention_mask.unsqueeze(1).unsqueeze(2)   # (B, 1, 1, S)
            mask = causal * pad.float()
        else:
            mask = causal

        x = self.token_emb(input_ids) * math.sqrt(self.d_model)
        x = self.pos_enc(x)

        for layer in self.layers:
            x = layer(x, mask)

        x      = self.norm(x)
        logits = self.output_proj(x)   # (B, S, vocab_size)
        return logits

    @torch.no_grad() #used to save memory and prevent crashes
    def generate(
        self,
        input_ids:      torch.Tensor,
        max_new_tokens: int   = 150,
        temperature:    float = 1.0,
        top_k:          int   = 50,
        top_p:          float = 0.9,
        eos_token_id:   int   = None,
    ) -> torch.Tensor: #autoregressive using top k sampling
    
        self.eval()
        generated = input_ids.clone()

        for _ in range(max_new_tokens):
            logits      = self.forward(generated)
            next_logits = logits[:, -1, :] / max(temperature, 1e-8)

            # top k filtering with sampling
            if top_k > 0:
                top_vals, _ = torch.topk(
                    next_logits, min(top_k, next_logits.size(-1)))
                threshold   = top_vals[:, -1].unsqueeze(-1)
                next_logits = next_logits.masked_fill(
                    next_logits < threshold, float("-inf"))

            # top-p filtering with top token prioritization
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(
                    next_logits, descending=True)
                cum_probs = torch.cumsum(
                    F.softmax(sorted_logits, dim=-1), dim=-1)
                remove    = cum_probs - F.softmax(sorted_logits, dim=-1) > top_p
                remove[:, 0] = False   
                indices_to_remove = remove.scatter(1, sorted_idx, remove)
                next_logits = next_logits.masked_fill(
                    indices_to_remove, float("-inf"))

            probs      = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            generated  = torch.cat([generated, next_token], dim=1)

            if eos_token_id is not None and next_token.item() == eos_token_id:
                break

        return generated

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)




#test_eval.py code below ---------------------------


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



#train.py code below--------------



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
matplotlib.use("Agg")   # noninteractive backend 

import matplotlib.pyplot as plt

from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction


# ─────────────────────────────────────────────────────────────────────────────
# Early Stopping
# ─────────────────────────────────────────────────────────────────────────────

class EarlyStopping: # earlystopping implemented based on validation loss


    def __init__(self, patience: int = 3, min_delta: float = 1e-4):
        self.patience  = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter   = 0

    def step(self, val_loss: float) -> bool: # true = stopped training

        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter   = 0
            return False
        self.counter += 1
        
        print(f"  [EarlyStopping] no improvement found in number of epochs =  " f"{self.counter}/{self.patience} epochs.")
        
        return self.counter >= self.patience



class Trainer:

    def __init__( # its very messy but .. it ensures no arguement or aprameter is left unchecked during training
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
        
        self.history = {  "train_loss": [], "val_loss":   [],"val_ppl":    [],"val_bleu":   [],}
        
        os.makedirs(output_dir, exist_ok=True)

        random.seed(seed) # randomziation and reproducibility seeds
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        if device.startswith("cuda"):
            torch.cuda.manual_seed_all(seed)

        self.early_stop = EarlyStopping(patience=es_patience) # numebr of steps on which no improvements stops

  

    def _get_dataloaders(self):
        
        train_loader = DataLoader( self.train_dataset, batch_size=self.batch_size, shuffle=True,  collate_fn=collate_fn, pin_memory=True, num_workers=0)
        
        
        val_loader = DataLoader( self.val_dataset,   batch_size=self.batch_size, shuffle=False, collate_fn=collate_fn, pin_memory=True, num_workers=0)
        
        
        test_loader = DataLoader( self.test_dataset,  batch_size=self.batch_size, shuffle=False, collate_fn=collate_fn, pin_memory=True, num_workers=0)
        
        
        return train_loader, val_loader, test_loader



    def _setup_optimizer(self, total_steps: int):
        
        optimizer = AdamW( self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)# adamw optimizer chosen
        
        scheduler = CosineAnnealingLR( optimizer, T_max=total_steps, eta_min=1e-6) # lr decay sued here
        
        return optimizer, scheduler



    def _compute_loss( # not jsut loss btu different metrics suage too
        self,
        logits: torch.Tensor,   
        labels: torch.Tensor,   #
    ) -> torch.Tensor:
        shift_logits = logits[:, :-1, :].contiguous()   
        
        
        shift_labels = labels[:, 1:].contiguous()        
        
        loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100)
        
        return loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1))

    @staticmethod # decorator
    
    def _perplexity(loss: float) -> float: #ppl
        return math.exp(loss) if loss < 100 else float("inf")

    def _compute_bleu(self, loader, num_samples: int = 200) -> float: # bleu through maths
        
        self.model.eval()
        
        smooth = SmoothingFunction().method1 # smoothing applied
        
        refs, hyps, count = [], [], 0


# a very messy implementation
        with torch.no_grad(): # important to prevent RAm crashes during runtime training or plotting
            
            for batch in loader:
                
                input_ids      = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels         = batch["labels"].to(self.device)
                logits         = self.model(input_ids, attention_mask)
                preds          = torch.argmax(logits[:, :-1, :], dim=-1).cpu().tolist()
                lbls           = labels[:, 1:].cpu().tolist()

                pad = self.tokenizer.pad_token_id
                
                for p, l in zip(preds, lbls):
                    pred_text = self.tokenizer.decode([t for t in p if t != pad],skip_special_tokens=True) 
                    # special tokens refer to tokens like EOS , SEp implemented in _init_tokenizer
                    ref_text  = self.tokenizer.decode( [t for t in l if t not in (-100, pad)], skip_special_tokens=True)
                    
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


    def train(self): # main training loop implemented here
        
        train_loader, val_loader, test_loader = self._get_dataloaders()
        
        total_steps = len(train_loader) * self.epochs
        
        optimizer, scheduler = self._setup_optimizer(total_steps)

        use_amp = self.device.startswith("cuda")
        
        scaler  = torch.amp.GradScaler("cuda") if use_amp else None  # gradscalar using gpu

        print(f"\n{'='*65}")
        
        print(f"  training  | using device: {self.device}  |  " f"epochs: {self.epochs}  |  batch: {self.batch_size}")
        print(f"  Steps/epoch: {len(train_loader)}  |  " f"Total steps: {total_steps}")
        
        print(f"{'='*65}\n")

        for epoch in range(1, self.epochs + 1): # training epochs

            self.model.train()
            epoch_loss = 0.0
            t0         = time.time()

            train_bar = tqdm( # progress bar showing epoch progress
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
                    torch.nn.utils.clip_grad_norm_( self.model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    
                    torch.nn.utils.clip_grad_norm_( self.model.parameters(), 1.0)
                    optimizer.step()

                scheduler.step()
                
                epoch_loss += loss.item()

                # shows loss in progress bar
                train_bar.set_postfix(loss=f"{loss.item():.4f}")

            avg_train_loss = epoch_loss / len(train_loader)

            self.model.eval() # valdiation
            
            val_loss  = 0.0 # initlization of val loss
            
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
                f"PPL: {val_ppl:.2f} | "
                f"BLEU: {val_bleu:.4f} | "
                f"Time: {elapsed:.1f}s"
            )

            if avg_val_loss < self.best_val_loss:
                self.best_val_loss = avg_val_loss
                self._save_checkpoint("best_model.pt")
                print("Saved best_model.pt") # saves best model

            self._save_checkpoint("last_model.pt")
            self._save_history()

            # ── Early stopping ───────────────────────────────────────────────
            if self.early_stop.step(avg_val_loss):
                print(f"\n[EarlyStopping]  early stop at epoch {epoch}. """)
                break

        self._plot_history()
        print(f"\nTraining complete. Best val loss: {self.best_val_loss:.4f}")


    def _save_checkpoint(self, name: str): # saving checkpoints and weights
        
        path = os.path.join(self.output_dir, name)
        
        torch.save(
            {
                "model_state_dict": self.model.state_dict(), # state dictionary
                "model_config":     self.model.config,   # this si the architecture config
                "tokenizer":        self.tokenizer, # tokenizer sued
                "history":          self.history, # history fo training
            },
            path,
        )

    def _save_history(self):
        path = os.path.join(self.output_dir, "history.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)


    def _plot_history(self):
        
        epochs = list(range(1, len(self.history["train_loss"]) + 1))

        # plotting loss during training
        plt.figure(figsize=(10, 4))
        plt.plot(epochs, self.history["train_loss"],marker="o", label="Train Loss")
        
        plt.plot(epochs, self.history["val_loss"],marker="s", label="Val Loss")
        
        plt.xlabel("Epoch"); plt.ylabel("Loss")
        plt.title("Training & Validation Loss")
        plt.legend(); plt.grid(True); plt.tight_layout()
        
        plt.savefig(os.path.join(self.output_dir, "loss_curves.png"), dpi=150)
        
        plt.close()

        # plotting ppl ------
        plt.figure(figsize=(10, 4))
        
        plt.plot(epochs, self.history["val_ppl"],marker="o", color="orange", label="Val Perplexity")
        plt.xlabel("Epoch"); plt.ylabel("Perplexity")
        plt.title("Validation Perplexity")
        
        plt.legend(); plt.grid(True); plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "ppl.png"), dpi=150)
        
        plt.close()

        # plotting bleu
        plt.figure(figsize=(10, 4))
        
        plt.plot(epochs, self.history["val_bleu"],marker="o", color="green", label="Val BLEU")
        plt.xlabel("Epoch"); plt.ylabel("BLEU")
        
        plt.title("Validation BLEU Score")
        
        plt.legend(); plt.grid(True); plt.tight_layout()
        
        plt.savefig(os.path.join(self.output_dir, "bleu.png"), dpi=150)
        
        
        plt.close()

        print(f"[Trainer] Plots saved → {self.output_dir}/")


#main.py code below --------------

#this file is the main orchestrator of the whole pipeline
#it does not call test_eval.py since that file is solely used to laod the ebst weight and perform inference

import os
import argparse
import torch

#the config below was initially supposed to be ina  seperate.py or text file but was placed here to prevent redundancy and
#keep the number of files minimum
CONFIG = {

    # path for dataset, placed in project directory locally for training
    "questions_path": "Questions.csv",
    "answers_path":   "Answers.csv",
    "tags_path":      "Tags.csv",      #later will be filters to python

    
    "filter_tag":     "python", # this filter ensures the domain is only python


    "sample_size":    50000, # since gpu was used, the sampl is in 5-figure digits, 
                             # 6-figure is also possible but takes a very significant amount of time to train   

# bnelow are simple ratios/percentages for the training,testing and avalidation split
    "train_ratio":    0.80,
    "val_ratio":      0.10,   
    #test split isnt needed, since the remaining is automatically used in the script for test

    
    "tokenizer_name": "openai-community/openai-gpt", #used this as mentioned in the assignment instructions
    "max_len":        256,    # for a sequence of inference, maximum tokens used

    # config for model architcture
    "d_model":        384,    # embedding / hidden dimension
    "nhead":          8,      # attention heads  (d_model % nhead must == 0)
    "num_layers":     6,      # number of transformer decoder blocks
    "d_ff":           1024,    # feed-forward inner dim (≥ d_model, typically 2×)
    "dropout":        0.1,

    # training hyperparameters
    "batch_size":     8,     # kept 8 since the local gpu is capable 
    "epochs":         25,
    "lr":             0.0001, #learning rate
    "weight_decay":   0.01,  # weight decay is used to prevent overfitting by penalizing large weights
    "es_patience":    6,      # this is for early stopping patience

    "seed":           42, #ensuring randmization
    "output_dir":     "outputs",   # outputs folder will be created and used to store outputs

}



#below is a parser to prevent config values from being hardcoded as less as possible
#it is still messy but works to rpevent repeatedly mentioning values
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

# even with aprser the word CONFIG is contantly used, it looks redundant but it was the ebst possible method available
#at the moment
def main():
    args = parse_args()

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

    # gpu check
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        name    = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[main] GPU : {name}  ({vram_gb:.1f} GB VRAM)")
    else:
        print("[main] No CUDA GPU detected using CPU .")

    print("\n[main] Active configuration:")
    for k, v in CONFIG.items():
        print(f"  {k:<20s}: {v}")
    print()

    # importing different files and their modules
    from data_utils import (init_tokenizer, init_collator,
                            load_and_merge, split_data, QADataset)
    from model import TransformerLM
    from train import Trainer

  #csvs loading and cleaning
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

    # tokenizer called
    tokenizer = init_tokenizer(CONFIG["tokenizer_name"], CONFIG["max_len"])
    init_collator(tokenizer, CONFIG["max_len"])

    # dataset frmation for training
    train_ds = QADataset(train_df)
    val_ds   = QADataset(val_df)
    test_ds  = QADataset(test_df)

    # calling model with congurations mentioned above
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

    # training called, as youc ans ee the config mentioned is using configs froma bove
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
# prininting to see progress or whats happening
    print(f"\n[main] Done!")
    print(f"  Best checkpoint → {CONFIG['output_dir']}/best_model.pt")
    print(f"  Graphs          → {CONFIG['output_dir']}/")
    print(f"\nRun  python test_eval.py  for interactive inference.")


if __name__ == "__main__":
    main()
