import math

def get_lr(step: int, warmup_steps: int, max_steps: int, base_lr: float, min_lr: float = None):
    """
    Cosine learning rate schedule with linear warmup.
    - Warmup: LR ramps from 0 up to base_lr over warmup_steps (prevents early instability)
    - Decay: LR follows a cosine curve down to min_lr over the rest of training
    """
    if min_lr is None:
        min_lr = base_lr * 0.1

    # Linear warmup
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps

    # Past the end — hold at minimum
    if step > max_steps:
        return min_lr

    # Cosine decay
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (base_lr - min_lr)
