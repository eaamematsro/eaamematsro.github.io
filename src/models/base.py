from __future__ import annotations
from typing import Dict, Iterable, Optional, Tuple, Any
from dataclasses import dataclass, field
import torch
import torch.nn as nn


@dataclass
class ModelConfig:
    name: str
    num_classes: Optional[int] = None
    pretrained: bool = False

    # set device and dtype
    dtype: Optional[str] = None # e.g., "float32", "float16", "bfloat16"
    device: Optional[str] = None # e.g., "cpu", "cuda", "mps"

class BaseModel(nn.Module):
    """Common interface for all models.
    
    Subclasses must implement:
    - `forward`
    - `from_config(cls, cfg: Dict[str, Any]) -> BaseModel`
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self._config : ModelConfig = config

    # ---- Lifecycle helpers ----
    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> BaseModel:
        """Instantiate model from config dictionary."""
        raise NotImplementedError
    
    def configure_device_dtype(self,) -> None:
        """Move model to specified device and dtype."""
        device = None
        self.device = device

        if getattr(self._config, "device", None):
            device = torch.device(self._config.device) # type: ignore
            self.to(device)
        if getattr(self._config, "dtype", None):
            dtype_map = {
                "float16": torch.float16,
                "float32": torch.float32,
                "bfloat16": torch.bfloat16,
            }
            dt = dtype_map.get(self._config.dtype, None) # type: ignore
            if dt is not None:
                self.to(dtype=dt)

    # ---- output head access (optional) ----
    def get_output_head(self) -> Optional[nn.Module]:
        """Return the output head module, if applicable."""
        return None

    def set_output_head(self, new_head: nn.Module) -> None:
        """Replace the output head with a new module."""
        raise NotImplementedError("set_output_head not implemented for this model.")
    
    # ---- Batch Norm control ----

    def set_batchnorm_model(self, train_bn: bool = False) -> None:
        """Set BatchNorm layers to train or eval mode."""
        for m in self.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                m.train(train_bn)
                m.track_running_stats = train_bn

    def freeze_backbone(self) -> None:
        """Freeze all layers except the output head."""
        for param in self.parameters():
            param.requires_grad = False

        head = self.get_output_head()
        if head is not None:
            for param in head.parameters():
                param.requires_grad = True
    
    def unfreeze_all(self) -> None:
        """Unfreeze all model parameters."""
        for param in self.parameters():
            param.requires_grad = True

    # ---- Parameter group helpers ----
    def parameter_groups(self, weight_decay: float = 0) -> Tuple[list[dict], dict[str, list[nn.Parameter]]]:
        """Return parameter groups with sensible defaults for optimizers."""
        # TODO: Add groups for LoRA, etc.

        decay, no_decay = [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name.endswith(".bias") or 'bn' in name.lower() or 'norm' in name.lower():
                no_decay.append(param)
            else:
                decay.append(param)
        return [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ], {'decay': decay, 'no_decay': no_decay}

    # --- Implement forward in subclasses ---
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        raise NotImplementedError("Subclasses must implement forward method.")
    