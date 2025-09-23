"""
This script is used to run a single run of the deltaL experiment. It compares the empirically observed change in loss
to the predicted change in loss using a second order Taylor expansion.

This experiment works on CIFAR-10 and CIFAR-100 datasets using ResNet-18 and ResNet-34 architectures.
It saves the results in a specified output directory.
- deltaL_vs_eta.csv: rows (eta, expected_deltaL, observed_deltaL_mean, observed_deltaL_std, num_samples)
- deltaL_summary.json: norm_g2, gHg, trHC, eta_star, m, repeats, trace_probes, perex_batch, full_batch_estimate
"""

import argparse
import json
import csv
from datetime import datetime
from pathlib import Path
import pdb
from unittest import loader
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import numpy as np
from src.models.factory import build_model
from src.ops.hvp import hvp
from src.ops.deltaL import expected_deltaL, eta_star

# Utility functions

def set_random_seed(seed: int = 0) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def make_run_dir(base_dir: str = 'runs', 
                 experiment_name: str = 'deltaL',
                 model_name: str = 'ResNet-18',
                 dataset: str = 'CIFAR-10') -> Path:
    date_time_stamp = datetime.now().strftime('%Y_%m_%d_%H%M%S')
    short_name = f"{dataset}/{model_name}/none".replace(" ", "").replace("-", "").lower()
    run_dir = Path(base_dir) / f"{experiment_name}" / short_name /f"{date_time_stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir

def flatten_params(params):
    return torch.cat([p.view(-1) for p in params])

def make_second_order_safe(model):
    for name, module in model.named_modules():
        if isinstance(module, nn.MaxPool2d):
            # match stride; avg-pool *is* twice differentiable
            repl = nn.AvgPool2d(kernel_size=module.kernel_size,
                                stride=module.stride,
                                padding=module.padding)
            # assign back into the parent
            parent = model
            *parents, leaf = name.split('.')
            for p in parents:
                parent = getattr(parent, p)
            setattr(parent, leaf, repl)
    return model

# Data and Model Setup

def build_dataloaders(root, dataset_name: str, batch_size: int = 128, num_workers: int = 2) -> DataLoader:
    """Builds and returns train and test dataloaders for CIFAR-10 or CIFAR-100."""
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    tfm = transforms.Compose([transforms.ToTensor(), transforms.Resize(224), normalize])

    if dataset_name == 'cifar10':
        train = torchvision.datasets.CIFAR10(root=root, train=True, download=True, transform=tfm)
        num_classes = 10
    elif dataset_name == 'cifar100':
        train = torchvision.datasets.CIFAR100(root=root, train=True, download=True, transform=tfm)
        num_classes = 100
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    dataloader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    
    return dataloader, num_classes

@torch.no_grad()
def eval_loss(loss_fn, model, batch):
    model.eval()
    inputs, targets = batch
    inputs, targets = inputs.to(model._config.device), targets.to(model._config.device)
    outputs = model(inputs)
    loss = loss_fn(outputs, targets)
    return loss.item()

def per_example_grads(loss_fn, model, batch):
    """Naive per-example grads: slow but simple."""
    params = [p for p in model.parameters() if p.requires_grad]
    P = sum(p.numel() for p in params)
    x, y = batch
    N = x.shape[0]
    G = torch.zeros(N, P, device=x.device, dtype=x.dtype)
    for i in range(N):
        model.zero_grad(set_to_none=True)
        loss = loss_fn(model(x[i:i+1]), y[i:i+1])
        grads = torch.autograd.grad(loss, params, retain_graph=False)
        G[i] = torch.cat([g.reshape(-1) for g in grads]).detach()
    return G

def estimate_trHC(loss_fn, model, loader, probes=32, per_ex_batch=256):
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    params = [p for p in model.parameters() if p.requires_grad]
    P = sum(p.numel() for p in params)
    it = iter(loader)
    acc = 0.0

    for _ in range(probes):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        x, y = batch
        if x.shape[0] > per_ex_batch:
            x, y = x[:per_ex_batch], y[:per_ex_batch]
        batch = (x.to(device), y.to(device))
        G = per_example_grads(loss_fn, model, batch)
        pdb.set_trace()
        gbar = G.mean(dim=0, keepdim=True)
        Z = torch.randn(P, device=device, dtype=dtype)
        X = (G - gbar)
        alpha = X @ Z
        Cz = (alpha.unsqueeze(1) * X).mean(dim=0)
        Hv = hvp(loss_fn,model, batch, Cz)
        acc += float(Z.dot(Hv).item())
    return acc / probes

def empirical_deltaL(loss_fn, model, loader, eta, repeats: int = 10):
    device = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    theta0 = [p.detach().clone().to(device) for p in params]
    delta_losses = []
    it = iter(loader)
    for _ in range(repeats):
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(loader)
            x, y = next(it)
        x, y = x.to(device), y.to(device)
        L0 = eval_loss(loss_fn, model, (x, y))
        for p in model.parameters():
            if p.grad is not None:
                p.grad = None
        
        loss = loss_fn(model(x), y)
        loss.backward()
        with torch.no_grad():
            for p in model.parameters():
                if p.grad is not None:
                    p -= eta * p.grad
        
        L1 = eval_loss(loss_fn, model, (x, y))
        delta_losses.append(L1 - L0)
        with torch.no_grad():
            for p, p0 in zip(model.parameters(), theta0):
                p.copy_(p0)
    
    arr = np.array(delta_losses)
    return float(arr.mean()), float(arr.std()), len(arr)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10","cifar100"])
    ap.add_argument("--data-root", default="./data/cifar")
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--m", type=int, default=32, help="SGD minibatch size")
    ap.add_argument("--repeats", type=int, default=100)
    ap.add_argument("--etas", type=float, nargs="+", default=[5e-4,1e-3,2e-3,4e-3,8e-3, 1.6e-2,
     3.2e-2, 6.4e-2, 1.28e-1, 2.56e-1])
    ap.add_argument("--trhc-probes", type=int, default=128)
    ap.add_argument("--perex-batch", type=int, default=256)
    ap.add_argument("--full-batch-estimate", type=int, default=50)
    args = ap.parse_args()

    simulation_arguments = {
        "base_dir": "./runs",
        "experiment_name": "deltaL",
        "num_workers": 4,
        "dataset": args.dataset,
        "data_root": args.data_root,
        "model": args.model,
        "device": args.device,
        "seed": args.seed,
        "m": args.m,
        "repeats": args.repeats,
        "etas": args.etas,
        "trhc_probes": args.trhc_probes,
        "perex_batch": args.perex_batch,
        "full_batch_estimate": args.full_batch_estimate,
    }

    deltaL_simulation(**simulation_arguments)

def deltaL_simulation(base_dir, experiment_name, dataset, data_root, num_workers, model, device, seed, m, 
                      repeats, etas, trhc_probes, perex_batch, full_batch_estimate):
    """Runs the deltaL experiment and saves results to disk.
    Args:
      base_dir: base directory to save results
      experiment_name: name of the experiment
      dataset: 'cifar10' or 'cifar100'
      data_root: path to store/load CIFAR data
      num_workers: number of data loading workers
      model: 'resnet18' or 'resnet34'
      device: 'cpu', 'cuda', or 'mps'
      seed: random seed
      m: SGD minibatch size for deltaL probes
      repeats: number of random trials per eta
      etas: list of learning rates to probe
      trhc_probes: number of probes to estimate tr(HC)
      perex_batch: batch size for per-example-gradients when estimating tr(HC)
      full_batch_estimate: number of minibatches to use when estimating full-batch gradient g
    """
    set_random_seed(seed)
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, switching to CPU")
        device = 'cpu'
    elif device == 'mps' and not torch.backends.mps.is_available():
        print("MPS not available, switching to CPU")
        device = 'cpu'

    device = torch.device(device)

    run_dir = make_run_dir(base_dir=base_dir, experiment_name=experiment_name, model_name=model, dataset=dataset)
    print(f"Run directory: {run_dir}")
    loader, num_classes = build_dataloaders(data_root, dataset, batch_size=m, num_workers=num_workers)

    model_name = model.lower()
    model = build_model({"name": model, "num_classes": num_classes, "pretrained": False, "device": device})
    model = make_second_order_safe(model)

    # Approx full-batch gradient g by averaging over several minibatches
    params = [p for p in model.parameters() if p.requires_grad]
    g_acc = torch.zeros(sum(p.numel() for p in params), device=device, dtype=params[0].dtype)
    loss_fn = nn.CrossEntropyLoss()

    for i, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        loss = loss_fn(model(x), y)
        grads = torch.autograd.grad(loss, params, retain_graph=False)
        g_acc += flatten_params(grads).detach()
        if i >= full_batch_estimate - 1:
            break

    g = g_acc / (full_batch_estimate) # estimate of the full-batch gradient
    norm_g2 = float(torch.dot(g, g).item())
    
    # Method 1: Diagonal of covariance
    # This is a rough estimate, but cheap and easy to compute
    # here we'll estimate the mini-batch covariance matrix using an online estimator
    mean_gradient = torch.zeros_like(g)
    mean_squared_gradient = torch.zeros_like(g)
    alpha = 0.5 # make this a tunable parameter later
    buffer = [] # Buffer to store residuals
    buffer_size = 100
    cov_rank = 50

    for i, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        loss = loss_fn(model(x), y)
        grads = torch.autograd.grad(loss, params, retain_graph=False)
        mean_gradient = (1 - alpha) * mean_gradient + alpha * flatten_params(grads).detach()
        mean_squared_gradient = (1 - alpha) * mean_squared_gradient + alpha * (flatten_params(grads).detach() ** 2)
        residual = flatten_params(grads).detach() - mean_gradient
        buffer.append(residual)

        if len(buffer) > buffer_size:
            Y = torch.stack(buffer, dim=1)  # Shape: (buffer_size, P)

            u_batch, s_batch, vh_batch = torch.svd_lowrank(Y, q=cov_rank, niter=1)

                # Take the top k singular vectors
            U_low_rank = u_batch @ torch.diag(s_batch)
            pdb.set_trace()

            buffer = [] # Clear the buffer

    diag_C = mean_squared_gradient - mean_gradient**2
    

    # Method 2: Low-rank covariance
    U = torch.zeros((sum(p.numel() for p in params), cov_rank), device=device, dtype=params[0].dtype)
    num_samples = 0
    for i, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        loss = loss_fn(model(x), y)
        grads = torch.autograd.grad(loss, params, retain_graph=False)
        g_i = flatten_params(grads).detach()
        diff = (g_i - mean_gradient).unsqueeze(1)  # Column vector
        
        pdb.set_trace()


    # Use a single minibatch to compute gHg
    x0, y0 = next(iter(loader))
    x0, y0 = x0.to(device), y0.to(device)
    model.zero_grad(set_to_none=True)
    L = loss_fn(model(x0), y0)
    g_list = torch.autograd.grad(L, params, create_graph=True)
    g_flat = torch.cat([gi.reshape(-1) for gi in g_list])
    Hv_list = torch.autograd.grad(g_flat, params, grad_outputs=g, retain_graph=False)
    Hv_flat = torch.cat([h.reshape(-1) for h in Hv_list])
    gHg = float(torch.dot(g, Hv_flat).item())

    trHC = estimate_trHC(loss_fn, model, loader, probes=trhc_probes, per_ex_batch=perex_batch)

    rows = [("eta","expected_deltaL","empirical_mean","empirical_se")]
    for eta in etas:
        exp_dL = expected_deltaL(norm_g2, gHg, trHC, eta, m)
        emp_mean, emp_std, samples = empirical_deltaL(loss_fn, model, loader, eta, repeats)
        rows.append(eta, exp_dL, emp_mean, emp_std, samples)
        print(f"η={eta:g} theory={exp_dL:.4e} empirical={emp_mean:.4e} ± {emp_std / samples**0.5:.1e}")

        with open(run_dir/"deltaL_vs_eta.csv","w",newline="") as f:
            csv.writer(f).writerows(rows)

    summary = {
        "norm_g2": norm_g2, "gHg": gHg, "trHC": trHC,
        "eta_star": eta_star(norm_g2, gHg, trHC, m),
        "m": m, "repeats": repeats, "etas": etas,
        "seed": seed, "trace_probes": trhc_probes,
        "perex_batch": perex_batch,
        "full_batch_estimate": full_batch_estimate,
        "model": model_name, "dataset": dataset,
    }

    (run_dir/"deltaL_summary.json").write_text(json.dumps(summary,indent=2))
    print("Saved outputs to", run_dir)

if __name__ == "__main__":
    main()