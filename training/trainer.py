import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import time

from model.config import ModelConfig
from model.fnet import FNet
from data.dataset import TokenDataset
from training.scheduler import get_lr


class Trainer:
    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self.device = cfg.device

        # Model
        self.model = FNet(cfg).to(self.device)
        print(f"Model: {self.model.num_parameters():,} parameters on {self.device}")

        # Data
        dataset = TokenDataset("data/raw/tokens.bin", seq_len=cfg.max_seq_len)
        self.loader = DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=(self.device == "cuda"),
            drop_last=True,
        )
        print(f"Data: {len(dataset):,} sequences, {len(self.loader):,} batches per epoch")

        # Optimizer - AdamW is the standard for transformers
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.learning_rate,
            betas=(0.9, 0.95),
            weight_decay=0.1,
        )

        # Loss - cross entropy for next-token prediction
        self.criterion = nn.CrossEntropyLoss()

        # Mixed precision scaler (only active on CUDA)
        self.use_amp = cfg.use_amp and self.device == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        Path(cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    def save_checkpoint(self, step: int):
        path = f"{self.cfg.checkpoint_dir}/step_{step}.pt"
        torch.save({
            "step": step,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "config": self.cfg,
        }, path)
        print(f"  saved checkpoint -> {path}")

    def train(self):
        self.model.train()
        step = 0
        t0 = time.time()

        while step < self.cfg.max_steps:
            for x, y in self.loader:
                if step >= self.cfg.max_steps:
                    break

                x = x.to(self.device, non_blocking=True)
                y = y.to(self.device, non_blocking=True)

                # Update learning rate for this step
                lr = get_lr(step, self.cfg.warmup_steps, self.cfg.max_steps, self.cfg.learning_rate)
                for pg in self.optimizer.param_groups:
                    pg["lr"] = lr

                # Forward pass (in mixed precision if on CUDA)
                self.optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", enabled=self.use_amp):
                    logits = self.model(x)                  # (B, T, vocab)
                    loss = self.criterion(
                        logits.view(-1, logits.size(-1)),   # (B*T, vocab)
                        y.view(-1),                         # (B*T,)
                    )

                # Backward pass with gradient scaling
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()

                # Logging
                if step % self.cfg.log_every == 0:
                    elapsed = time.time() - t0
                    ppl = torch.exp(loss).item()
                    print(f"step {step:6d} | loss {loss.item():.4f} | ppl {ppl:8.2f} | lr {lr:.2e} | {elapsed:.0f}s")

                # Checkpoint
                if step > 0 and step % self.cfg.save_every == 0:
                    self.save_checkpoint(step)

                step += 1

        self.save_checkpoint(step)
        print("Training complete.")