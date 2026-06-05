from datasets import load_dataset
from pathlib import Path
from tqdm import tqdm

def download_corpus(out_path: str = "data/raw/wiki.txt"):
    """
    Downloads WikiText-103 and writes it to a signle plain text file.
    """
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    print("Downloading WikiText-103...")
    ds = load_dataset("wikitext", "wikitext-103-v1", split="train")

    print(f"Writing {len(ds):,} lines to {out_path}...")
    with open(out_path, "w", encoding="utf-8") as f:
        for item in tqdm(ds):
            text = item["text"].strip()
            if text:                       # skip empty lines
                f.write(text + "\n")

    print(f"Done. Corpus saved to {out_path}")


if __name__ == "__main__":
    download_corpus()