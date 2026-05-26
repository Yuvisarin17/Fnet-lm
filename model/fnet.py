import torch
import torch.nn as nn
from .config import ModelConfig

class FourierMixer(nn.Module):
    """ Zero paramter token mixer. Replacves self-attention entirely with Fourier transforms. """
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Cast to float32 for numerical stability on CUDA in fp16 mode
        # fft2 applies FFT across both sequence and hidden dimensions at once
        return torch.real(torch.fft.fft2(x.float())).to(x.dtype)
    
class FeedForward(nn.Module):
    """ Standard feedforward MLP with one hidden layer and GELU activation. """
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
    """ One complete Layer: Fourier mixer + FFN, each wrapped in residual + LayerNorm. """
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.mixer = FourierMixer()
        self.norm1 = nn.LayerNorm(cfg.hidden_dim)
        self.ffn = FeedForward(cfg)
        self.norm2 = nn.LayerNorm(cfg.hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.mixer(x))  # Fourier mixer with residual connection
        x = self.norm2(x + self.ffn(x))    # FFN with residual connection
        return x
    
class FNet(nn.Module):
    """ Full Model: embedding -> N FNetBlocks -> language model head."""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.hidden_dim)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.hidden_dim)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.Sequential(*[FNetBlock(cfg) for _ in range(cfg.num_layers)])
        self.norm = nn.LayerNorm(cfg.hidden_dim)
        self.head = nn.Linear(cfg.hidden_dim, cfg.vocab_size, bias=False)
        self.head.weight = self.token_emb.weight  # tie weights

        self._init_weights()
        
    def _init_weights(self):
        """Small normal init on embeddings."""
        nn.init.normal_(self.token_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)


    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        B, T = token_ids.shape
        assert T <= self.cfg.max_seq_len, f"Sequence length {T} exceeds model's maximum of {self.cfg.max_seq_len}"
        positions = torch.arange(T, device=token_ids.device)
        x = self.drop(self.token_emb(token_ids) + self.pos_emb(positions))
        x = self.blocks(x)
        x = self.norm(x)
        return self.head(x)
    
    def num_parameters(self) -> int: 
        return sum(p.numel() for p in self.parameters())