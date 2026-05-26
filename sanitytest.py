from model.config import ModelConfig
from model.fnet import FNet
import torch

cfg = ModelConfig()
model = FNet(cfg)

print(f"Parameters: {model.num_parameters():,}")
# → Parameters: 25,178,112

x = torch.randint(0, cfg.vocab_size, (2, 128))
logits = model(x)
print(f"Output shape: {logits.shape}")
# → Output shape: torch.Size([2, 128, 32000])