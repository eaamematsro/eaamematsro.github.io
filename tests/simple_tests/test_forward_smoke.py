import torch
from src.models.factory import build_model

def test_resnet18_forward_cpu(device):
    cfg = {"name": "resnet18", "num_classes": 10, "pretrained": False, "device": "cpu"}
    m = build_model(cfg, adapter_cfg=None)
    m.to(device).eval()
    x = torch.randn(2, 3, 224, 224, device=device)
    with torch.no_grad():
        y = m(x)
    assert y.shape == (2, 10)