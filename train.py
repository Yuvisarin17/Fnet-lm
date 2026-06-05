from model.config import ModelConfig
from training.trainer import Trainer

if __name__ == "__main__":
    cfg = ModelConfig()
    trainer = Trainer(cfg)
    trainer.train()
