from data.tokenizer import KakaTokenizer

tok = KakaTokenizer("data/tokenizer")
text = "Kaka, what is the binding energy of a helium nucleus?"
ids = tok.encode(text)
print("Text:    ", text)
print("Token IDs:", ids)
print("Count:   ", len(ids), "tokens")
print("Decoded: ", tok.decode(ids))
print("Vocab:   ", tok.vocab_size)
print("Special: ", f"bos={tok.bos_id} eos={tok.eos_id} pad={tok.pad_id} unk={tok.unk_id}")
