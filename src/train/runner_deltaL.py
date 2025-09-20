from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, Tuple
import json, random

import numpy as np
import torch
from torch import nn

from src.models.factory import build_model
from src.data.dataloaders import build_dataloaders
from src.ops.deltaL import expected_deltaL, eta_star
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
