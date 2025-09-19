from __future__ import annotations
from typing import Dict, Type, Any
from .registry import get as get_model
from . import resnet

# TODO: Implement adapter support

def build_model(model_cfg: Dict[str, Any], adapter_cfg: Dict[str, Any] | None = None):
    """Build model from config dictionary.
    Example model_cfg: {
        "name": "resnet18",
        "num_classes": 10,
        "pretrained": True,
        "dtype": "float32",
        "device": "cuda"
    }
    """
    model_name = model_cfg.get("name")
    cls = get_model(model_name)
    model = cls.from_config(model_cfg)
    return model
