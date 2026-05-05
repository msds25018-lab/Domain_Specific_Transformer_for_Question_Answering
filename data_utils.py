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
