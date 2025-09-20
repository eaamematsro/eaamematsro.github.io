# src/data/dataloaders.py
from torch.utils.data import DataLoader
import torchvision.transforms as T, torchvision

def build_dataloaders(data_cfg, train_cfg):
    name = data_cfg["name"].lower()
    root = data_cfg.get("root", "./data")
    nw = int(data_cfg.get("num_workers", 4))
    bs = int(train_cfg.get("batch_size", 256))
    tfm = T.Compose([
        T.ToTensor(), T.Resize(224),
        T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    if name == "cifar100":
        ds = torchvision.datasets.CIFAR100(root=root, train=True, download=True, transform=tfm)
        num_classes = 100
    elif name == "cifar10":
        ds = torchvision.datasets.CIFAR10(root=root, train=True, download=True, transform=tfm)
        num_classes = 10
    else:
        raise ValueError(f"Unknown dataset {name}")
    loader = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=True)
    return loader, num_classes