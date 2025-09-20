import random
import numpy as np
import torch


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def run_deltaL_experiment(cfg: dict):
    _set_seed(int(cfg["train"].get("seed", 0)))