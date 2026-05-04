import torch
import transformers
import bs4

print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("cuda device count:", torch.cuda.device_count())
    print("device name:", torch.cuda.get_device_name(0))
print("transformers:", transformers.__version__)
print("beautifulsoup4:", bs4.__version__)
