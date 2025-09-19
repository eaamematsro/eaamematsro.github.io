import torch
from src.models.factory import build_model

def test_parameter_groups_split_bias_bn():
    cfg = {"name": "resnet18", "num_classes": 10, "pretrained": False, "device": "cpu"}
    m = build_model(cfg, adapter_cfg=None)
    groups, _ = m.parameter_groups(weight_decay=0.1)
    assert len(groups) == 2
    assert groups[1]["weight_decay"] == 0.0
    assert len(groups[0]["params"]) > 0
    assert len(groups[1]["params"]) > 0

def test_batchnorm_mode_switch():
    cfg = {"name": "resnet18", "num_classes": 10, "pretrained": False, "device": "cpu"}
    m = build_model(cfg, adapter_cfg=None)
    m.eval()
    m.set_batchnorm_model(train_bn=True)
    bn_layers = [mod for mod in m.modules() if isinstance(mod, 
    (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d))]
    assert any(layer.training for layer in bn_layers)