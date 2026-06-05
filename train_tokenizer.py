from data.tokenizer import train_tokenizer

train_tokenizer(
    input_files=["data/raw/wiki.txt"],
    save_dir="data/tokenizer",
    vocab_size=32000,
)