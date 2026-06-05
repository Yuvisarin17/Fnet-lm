from dataclasses import dataclass
import torch

@dataclass
class ModelConfig:

    # Architecture parameters
    vocab_size: int = 32000
    hidden_dim: int = 256       # size of every token's representation vector
    ffn_dim: int = 1024         # 4x size of hidden_dim
    num_layers: int = 6         # number of FNetBlocks stacked
    max_seq_len: int = 512      # maximum sequence length
    dropout: float = 0.1        # dropout rate

    # Training parameters
    batch_size: int = 24        # per-GPU batch size
    learning_rate: float = 3e-4 # learning rate for AdamW optimizer
    warmup_steps: int = 1000    # number of steps to linearly warm up the learning rate
    max_steps: int = 100_000    # total number of training steps
    grad_clip: float = 1.0      # maximum gradient norm 
    accum_steps: int = 2        # micro-batches per optimizer step (saves VRAM)

    # Hardware parameters
    device: str = "cuda" if torch.cuda.is_available() else "cpu"  # device to train on
    use_amp: bool = True        # mixed precision
    compile_model: bool = True  # whether to use torch.compile for faster training

    # Checkpointing parameters
    save_every: int = 2000      # save a checkpoint every N steps
    checkpoint_dir: str = "checkpoints" 

    # Logging parameters
    log_every: int = 100        # log training metrics every N steps