import torch
from torch import nn
from src.ops.hvp import hvp
from src.ops.deltaL import expected_deltaL

class TinyLin(nn.Module):
    def __init__(self, d_in=4, d_out=3):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out, bias=False)
    def forward(self, x):
        return self.lin(x)

def quad_loss(model, batch):
    x, y = batch
    pred = model(x)
    return ((pred - y)**2).mean()

def test_hvp_consistency():
    torch.manual_seed(0)
    m = TinyLin()
    x = torch.randn(5, 4)
    y = torch.randn(5, 3)
    v = torch.randn(sum(p.numel() for p in m.parameters()))
    Hv = hvp(quad_loss, m, (x, y), v)
    assert Hv.shape == v.shape

def test_expected_deltaL_sign_when_no_noise_no_curvature():
    norm_g2 = 3.0
    gHg = 0.0
    trHC = 0.0
    eta = 1e-2
    m = 128
    dL = expected_deltaL(norm_g2, gHg, trHC, eta, m)
    assert dL < 0.0