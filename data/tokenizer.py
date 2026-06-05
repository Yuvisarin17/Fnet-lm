from tokenizers import ByteLevelBPETokenizer, Tokenizer
from pathlib import Path

SPECIAL_TOKENS = ["<pad>", "<sos>", "<eos>", "<unk>"]


def train_tokenizer(
    input_files: list[str],
    save_dir: str = "data/tokenizer",
    vocab_size: int = 32000,
):
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(
        files=input_files,
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
    )
    tokenizer.save(f"{save_dir}/tokenizer.json")
    print(f"Tokenizer saved to {save_dir}/tokenizer.json with vocab size {vocab_size}")


class KakaTokenizer:
    def __init__(self, load_dir: str = "data/tokenizer"):
        self.tokenizer = Tokenizer.from_file(f"{load_dir}/tokenizer.json")
        self.pad_id = self.tokenizer.token_to_id("<pad>")
        self.unk_id = self.tokenizer.token_to_id("<unk>")
        self.bos_id = self.tokenizer.token_to_id("<sos>")
        self.eos_id = self.tokenizer.token_to_id("<eos>")

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids)

    def encode_with_special(self, text: str) -> list[int]:
        return [self.bos_id] + self.encode(text) + [self.eos_id]

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()
