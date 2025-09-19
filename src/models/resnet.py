from __future__ import annotations

import torch
import torch.nn as nn
import torchvision
from typing import Any, Dict, Optional
from .base import BaseModel, ModelConfig
from .registry import register

class ResNetBase(BaseModel):
    """Base class for ResNet models."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.config = config
        self.backbone: nn.Module = nn.Module()

    def configure_device_dtype(self):
        if self.config.device is not None:
            self.to(self.config.device)
        if self.config.dtype is not None:
            self.to(self.config.dtype)

    def get_output_head(self) -> Optional[nn.Module]:
        return self.backbone.fc # type: ignore

    def set_output_head(self, new_head: nn.Module) -> None:
        self.backbone.fc = new_head # type: ignore
    
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.backbone(x, **kwargs)
    
@register("resnet18")
class ResNet18(ResNetBase):
    """ResNet-18 model."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)

        weights = None
        self.backbone = torchvision.models.resnet18(weights=weights)

        if config.num_classes is not None:
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Linear(in_features, config.num_classes)
        self.configure_device_dtype()

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> ResNet18:
        model_config = ModelConfig(
            name="resnet18",
            num_classes=cfg.get("num_classes", None),
            pretrained=cfg.get("pretrained", False),
            dtype=cfg.get("dtype", None),
            device=cfg.get("device", None),
        )
        return cls(model_config)

@register("resnet34")
class ResNet34(ResNetBase):
    """ResNet-34 model."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)

        weights = None
        self.backbone = torchvision.models.resnet34(weights=weights)

        if config.num_classes is not None:
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Linear(in_features, config.num_classes)
        self.configure_device_dtype()

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> ResNet34:
        model_config = ModelConfig(
            name="resnet34",
            num_classes=cfg.get("num_classes", None),
            pretrained=cfg.get("pretrained", False),
            dtype=cfg.get("dtype", None),
            device=cfg.get("device", None),
        )
        return cls(model_config)
