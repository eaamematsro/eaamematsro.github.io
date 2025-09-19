import torch.nn as nn
from src.models.registry import list_models
from src.models.factory import build_model

def test_registry_has_resnet_models():
    models = list_models()
    assert "resnet18" in models
    assert "resnet34" in models

def test_build_resnet18():
    cfg = {
        "name": "resnet18",
        "num_classes": 10,
        "pretrained": False,
        "device": "cpu",
        "dtype": "float32",
    }
    model = build_model(cfg)
    assert model._config.name == "resnet18"
    assert model._config.num_classes == 10
    assert isinstance(model, nn.Module)
    head = model.get_output_head() # type: ignore
    assert head is not None
    assert head.out_features == 10