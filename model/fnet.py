import torch
import torch.nn as nn
from .config import ModelConfig


class FFTCausalConv(nn.Module):
    """
    Causal long-convolution computed via FFT — O(n log n), strictly causal.

    Replaces FNet's global 2D FFT (which leaks future tokens) with a
    per-channel learnable filter applied as a causal convolution. This is
    the same efficiency trick used by S4 / Hyena: convolution in the time
    domain == pointwise multiply in the frequency domain.

    Causality comes from two things:
      1. The filter is indexed from 0, so output[t] only blends inputs at
         positions t, t-1, t-2, ...  (never t+1).
      2. Zero-padding to 2*T before the FFT turns the circular convolution
         the FFT computes into a true linear (causal) convolution, with no
         wraparound from the sequence end back to the start.
    """
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.hidden_dim = cfg.hidden_dim
        # one learnable filter per channel, length = max sequence length
        self.filter = nn.Parameter(torch.randn(cfg.hidden_dim, cfg.max_seq_len) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        B, T, D = x.shape
        x = x.transpose(1, 2)            # (B, D, T) — conv runs along time per channel
        k = self.filter[:, :T]           # (D, T) — trim filter to this sequence length

        fft_len = 2 * T                  # zero-pad target: makes circular conv == causal linear conv

        # FFT in float32 for numerical stability, then multiply in frequency domain
        x_f = torch.fft.rfft(x.float(), n=fft_len)   # (B, D, fft_len//2 + 1)
        k_f = torch.fft.rfft(k.float(), n=fft_len)   # (D, fft_len//2 + 1)
        y = torch.fft.irfft(x_f * k_f, n=fft_len)    # (B, D, fft_len)
        y = y[..., :T]                   # keep first T outputs — the causal part

        return y.transpose(1, 2).to(x.dtype)   # back to (B, T, D)


class FeedForward(nn.Module):
    """Where the learning happens — standard transformer FFN."""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.ffn_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.ffn_dim, cfg.hidden_dim),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FNetBlock(nn.Module):
    """One block: causal FFT conv mixer + FFN, each with residual + LayerNorm."""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.mixer = FFTCausalConv(cfg)
        self.norm1 = nn.LayerNorm(cfg.hidden_dim)
        self.ffn   = FeedForward(cfg)
        self.norm2 = nn.LayerNorm(cfg.hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.mixer(x))
        x = self.norm2(x + self.ffn(x))
        return x


class FNet(nn.Module):
    """Full model: embeddings -> N causal FNetBlocks -> LM head."""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.hidden_dim)
        self.pos_emb   = nn.Embedding(cfg.max_seq_len, cfg.hidden_dim)
        self.drop      = nn.Dropout(cfg.dropout)
        self.blocks    = nn.Sequential(*[FNetBlock(cfg) for _ in range(cfg.num_layers)])
        self.norm      = nn.LayerNorm(cfg.hidden_dim)
        self.head      = nn.Linear(cfg.hidden_dim, cfg.vocab_size, bias=False)
        self.head.weight = self.token_emb.weight   # weight tying

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.token_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        B, T = token_ids.shape
        assert T <= self.cfg.max_seq_len, f"Sequence length {T} exceeds max {self.cfg.max_seq_len}"
        positions = torch.arange(T, device=token_ids.device)
        x = self.drop(self.token_emb(token_ids) + self.pos_emb(positions))
        x = self.blocks(x)
        x = self.norm(x)
        return self.head(x)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())