import torch
from src.models.adapters import LoRaAdapter, InputSideAdapter

def test_lora_adapter_shapes():
    lora = LoRaAdapter(input_dim=16, rank=4, alpha=2.0)
    x = torch.randn(5, 16)
    y = lora(x)
    assert y.shape == (5, 16)

def test_input_side_adapter_shapes():
    ada = InputSideAdapter(in_features=16, rank=4)
    x = torch.randn(5, 16)
    y = ada(x)
    assert y.shape == (5, 16)