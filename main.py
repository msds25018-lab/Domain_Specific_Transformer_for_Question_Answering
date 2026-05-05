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
