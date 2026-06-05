import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from tqdm import tqdm
from data.tokenizer import KakaTokenizer


def tokenize_corpus(
    text_file: str = "data/raw/wiki.txt",
    out_file: str = "data/raw/tokens.bin",
    tokenizer_dir: str = "data/tokenizer",
):
    """
    Tokenize the whole corpus once and save as a flat uint16 array.
    uint16 works because our vocab (32000) fits under 65535.
    Run once — training reads this binary directly.
    """
    tok = KakaTokenizer(tokenizer_dir)
    all_ids = []

    print("Tokenizing corpus...")
    with open(text_file, "r", encoding="utf-8") as f:
        for line in tqdm(f):
            line = line.strip()
            if line:
                all_ids.extend(tok.encode(line))

    arr = np.array(all_ids, dtype=np.uint16)
    arr.tofile(out_file)
    print(f"Saved {len(arr):,} tokens to {out_file}")


class TokenDataset(Dataset):
    """
    Serves (input, target) pairs for next-token prediction.
    target is just input shifted one position right — the model
    learns to predict each next token from all previous ones.
    """
    def __init__(self, bin_file: str = "data/raw/tokens.bin", seq_len: int = 512):
        self.seq_len = seq_len
        # memmap = read from disk without loading 500MB into RAM
        self.data = np.memmap(bin_file, dtype=np.uint16, mode="r")

    def __len__(self):
        # number of full sequences we can extract
        return (len(self.data) - 1) // self.seq_len

    def __getitem__(self, idx):
        start = idx * self.seq_len
        chunk = self.data[start : start + self.seq_len + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1])   # tokens 0..n-1
        y = torch.from_numpy(chunk[1:])    # tokens 1..n (shifted)
        return x, y


if __name__ == "__main__":
    tokenize_corpus()
