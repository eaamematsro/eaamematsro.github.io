from __future__ import annotations
import math
from typing import Optional
import torch
import torch.nn as nn


class LoRaAdapter(nn.Module):
    """LoRa Adapter module for efficient fine-tuning.

    This module implements a low-rank adaptation layer that can be
    inserted into existing models to enable parameter-efficient
    fine-tuning.

    Reference:
    Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., ... & Chen, W. (2021).
    LoRA: Low-Rank Adaptation of Large Language Models. arXiv preprint arXiv:2106.09685.
    """

    def __init__(self, input_dim: int, output_dim: int, rank: int = 4, alpha: float = 1.0):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = self.alpha / self.rank

        # Down projection
        self.down_proj = nn.Linear(input_dim, rank, bias=False)
        # Up projection
        self.up_proj = nn.Linear(rank, output_dim, bias=False)

        # Initialize weights
        nn.init.kaiming_uniform_(self.down_proj.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the LoRa adapter."""
        return x + self.up_proj(self.down_proj(x)) * self.scaling
    

class InputSideAdapter(nn.Module):
    """ Input-side adapter inserted into the input side of a layer.
    $$y = U \phi(V^\top x)$$
    """

    def __init__(self, in_features: int, rank: int = 5, 
                 non_lin: Optional[nn.Module] = None):
        super().__init__()
        
        # Define the low-rank matrices
        self.V_ilr = nn.Linear(in_features, rank, bias=False)
        self.U_ilr = nn.Linear(rank, in_features, bias=False)

        # Initialize weights
        self.initialize_weights()
        
        # Set default non-linearity to ReLU if none provided
        self.phi = non_lin if non_lin is not None else nn.ReLU() 

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.U_ilr(self.phi(self.V_ilr(x)))
    
    def initialize_weights(self) -> None:
        """Initialize weights of the adapter."""
        std = 1 / math.sqrt(self.V_ilr.in_features)
        nn.init.normal_(self.V_ilr.weight, mean=0.0, std=std)
        nn.init.normal_(self.U_ilr.weight, mean=0.0, std=std)
