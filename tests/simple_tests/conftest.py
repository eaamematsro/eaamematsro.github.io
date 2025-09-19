import pytest
import torch

@pytest.fixture(autouse=True)
def set_seed():
    torch.manual_seed(0)
    yield

@pytest.fixture(scope="session")
def device():
    return torch.device("cpu")
