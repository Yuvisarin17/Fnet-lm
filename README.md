# FNet-style Causal Language Model

A 12.3M-parameter language model in PyTorch that mixes tokens with FFTs instead of self-attention.

[FNet](https://arxiv.org/abs/2105.03824) (Lee-Thorp et al.) replaces attention with a parameter-free 2D Fourier transform. That transform lets every token see future tokens, so it can't be used directly to train a next-token predictor. This version replaces it with a learnable filter per channel, applied as a causal convolution through the FFT. The inputs are zero-padded to twice the sequence length so nothing wraps around from the end of the sequence.

| Setting | Value |
|---|---|
| Parameters | 12,269,568 |
| Layers | 6 |
| Hidden size / FFN size | 256 / 1024 |
| Context length | 512 |
| Vocabulary | 32,000 |

Training uses mixed precision and gradient accumulation to fit on an 8 GB GPU.

## Layout

- `model/`: config and architecture
- `data/`: tokenizer, preparation and dataset
- `training/`: trainer and learning-rate schedule

## Status

No trained checkpoint or benchmark results are published yet.
