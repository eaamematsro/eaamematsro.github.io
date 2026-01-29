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
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import numpy as np
from src.models.factory import build_model
from src.ops.hvp import hvp
from src.ops.deltaL import expected_deltaL, eta_star
from src.PlottingTools.plotting_functions import make_axis_nice, set_plt_params
import matplotlib.pyplot as plt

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
    return torch.cat([p.reshape(-1) for p in params])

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
        test = torchvision.datasets.CIFAR10(root=root, train=False, download=True, transform=tfm)
        num_classes = 10
    elif dataset_name == 'cifar100':
        train = torchvision.datasets.CIFAR100(root=root, train=True, download=True, transform=tfm)
        test = torchvision.datasets.CIFAR100(root=root, train=False, download=True, transform=tfm)
        num_classes = 100
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test, batch_size=2 * batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, num_classes, test_loader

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

def per_batch_grads(loss_fn, model, loader, batches=10):
    """Computes gradients on several batches and returns them as a matrix."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    params = [p for p in model.parameters() if p.requires_grad]
    it = iter(loader)
    G = []
    for _ in range(batches):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)

        x, y = batch
        x, y = x.to(device), y.to(device)
        model.zero_grad(set_to_none=True)

        loss = loss_fn(model(x), y)
        grads = torch.autograd.grad(loss, params, retain_graph=False)
        g_flat = torch.cat([g.reshape(-1) for g in grads])
        G.append(g_flat)
    G = torch.stack(G, dim=0)
    return G

def estimate_trHC(loss_fn, model, loader, probes=32, per_ex_batch=256):
    """Estimates tr(HC) using Hutchinson's method with per-example gradients.
    Args:
      loss_fn: loss function
      model: neural network model
      loader: dataloader for the training data
      probes: number of Hutchinson probes
      per_ex_batch: number of batches to use to estimate the per-example gradients
    Returns:"""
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
        batch = (x.to(device), y.to(device))

        if x.shape[0] > per_ex_batch:
            x, y = x[:per_ex_batch], y[:per_ex_batch]
        batch = (x.to(device), y.to(device))

        # estimate gradient covariance using per-example gradients
        G = per_example_grads(loss_fn, model, batch)
        gbar = G.mean(dim=0, keepdim=True)

        Z = torch.empty(P, device=device, dtype=dtype).bernoulli_(0.5).mul_(2).add_(-1)
        X = (G - gbar)
        alpha = X @ Z
        Cz = (alpha.unsqueeze(1) * X).sum(dim=0) / (X.shape[0] - 1)
        Hv = hvp(loss_fn,model, batch, Cz)
        acc += float(Z.dot(Hv).item())
    return acc / probes

def estimate_trHC_perexample(
    loss_fn,
    model,
    loader,
    probes: int = 64,        # Hutch probes
    examples: int = 256,    # total per-example grads per probe (across batches)
    hvp_batches: int = 32,   # minibatches to average per HVP (population H)
):
    """
    Estimates tr(H C) with C = Cov[g_i] (per-example covariance).
    Returns a scalar (no 1/m scaling). Apply WR/WOR scaling outside for C_m.
    """
    device = next(model.parameters()).device
    dtype  = next(model.parameters()).dtype
    params = [p for p in model.parameters() if p.requires_grad]
    P = sum(p.numel() for p in params)

    model.eval()  # freeze BN/Dropout; turn off augmentations in the dataset

    def _flatten(ts):
        return torch.cat([t.reshape(-1) for t in ts if t is not None])

    def avg_Hv(v: torch.Tensor) -> torch.Tensor:
        """Hv ≈ (1/K) Σ_b H_b v via Pearlmutter; averages over fresh minibatches."""
        v = v.detach()
        acc = torch.zeros_like(v)
        it2 = iter(loader)
        for _ in range(hvp_batches):
            try:
                xb, yb = next(it2)
            except StopIteration:
                it2 = iter(loader); xb, yb = next(it2)
            xb, yb = xb.to(device), yb.to(device)
            Lb = loss_fn(model(xb), yb)  # reduction="mean"
            gb = torch.autograd.grad(Lb, params, create_graph=True)
            gb_flat = _flatten(gb)      # carries graph
            dot = torch.dot(gb_flat, v)
            Hv_b = torch.autograd.grad(dot, params)  # second backward
            acc += _flatten(Hv_b).detach()
        return acc / hvp_batches

    def collect_perexample_rows(r: int) -> torch.Tensor:
        """Return centered per-example gradient matrix X ∈ R^{r×P}."""
        rows, seen = [], 0
        it1 = iter(loader)
        while seen < r:
            try:
                xb, yb = next(it1)
            except StopIteration:
                it1 = iter(loader); xb, yb = next(it1)
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            losses = torch.nn.functional.cross_entropy(logits, yb, reduction="none")
            for j in range(len(losses)):
                model.zero_grad(set_to_none=True)
                losses[j].backward(retain_graph=True)
                g_flat = _flatten([p.grad for p in params])
                rows.append(g_flat.detach().clone())
                seen += 1
                if seen >= r:
                    break
        G = torch.stack(rows, dim=0)         # (r, P)
        gbar = G.mean(0, keepdim=True)
        X = G - gbar                         # centered per-example grads u_i
        return X

    acc = 0.0
    for _ in range(probes):
        # Hutchinson: tr(HC) = E_z[z^T H (C z)], with Cz = X^T(Xz)/(r-1)
        X = collect_perexample_rows(examples)   # (r, P)
        r = X.size(0)
        z = torch.empty(P, device=device, dtype=dtype).bernoulli_(0.5).mul_(2).add_(-1)
        Cz = (X.T @ (X @ z)) / (r - 1)         # unbiased covariance application
        HCz = avg_Hv(Cz)                       # population HVP (averaged)
        acc += float(z @ HCz)

    return acc / probes   # ≈ tr(H C)  (per-example)

def empirical_deltaL(loss_fn, model, eta, root: str, dataset_name: str, repeats: int = 10, batch_size: int = 256, test_loader=None):
    device = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    theta0 = [p.detach().clone().to(device) for p in params]
    if test_loader is None:
         train_loader, _, test_loader = build_dataloaders(root, dataset_name, batch_size=batch_size)
    else:
        train_loader, _, _ = build_dataloaders(root, dataset_name, batch_size)
    delta_losses = []
    it = iter(train_loader)
    test_it = iter(test_loader)
    x_test, y_test = next(test_it)
    x_test, y_test = x_test.to(device), y_test.to(device)
    for _ in range(repeats):
        model.eval()

        # evaluate the initial loss on the test set
        with torch.no_grad():
            # evaluate the initial loss on the test set
            L0 = eval_loss(loss_fn, model, (x_test, y_test))

        model.train()
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(train_loader)
            x, y = next(it)

        x, y = x.to(device), y.to(device)

        
        # limit the batch size to the specified batch_size if needed
        assert x.shape[0] == batch_size, f"Batch size of the dataloader {x.shape[0]} does not match the specified batch_size {batch_size}"

        
        for p in model.parameters():
            if p.grad is not None:
                p.grad = None
        
        loss = loss_fn(model(x), y)
        loss.backward()
        with torch.no_grad():
            for p in model.parameters():
                if p.grad is not None:
                    p -= eta * p.grad
        # Evaluate the new loss on the test set
        model.eval()
        with torch.no_grad():
            # evaluate the initial loss on the test set
            L1 = eval_loss(loss_fn, model, (x_test, y_test))
        delta_losses.append(L1 - L0)
        with torch.no_grad():
            for p, p0 in zip(model.parameters(), theta0):
                p.copy_(p0)
    
    arr = np.array(delta_losses)
    return float(arr.mean()), float(arr.std()), len(arr)

def deltaL_simulation(base_dir, experiment_name, dataset, data_root, num_workers, model, device, seed, ms, m,
                      repeats, eta, trhc_probes, perex_batch, full_batch_estimate, quad_form_samples):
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
      ms: list of SGD minibatch sizes for deltaL probes
      m: batch size for estimating tr(HC)
      repeats: number of random trials per eta
      eta: learning rate of the model
      trhc_probes: number of probes to estimate tr(HC)
      perex_batch: batch size for per-example-gradients when estimating tr(HC)
      full_batch_estimate: number of minibatches to use when estimating full-batch gradient g
      quad_form_samples: number of minibatches to use when estimating g^T H g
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
    train_loader, num_classes, test_loader = build_dataloaders(data_root, dataset, batch_size=m, num_workers=num_workers)
    dataset_size = len(train_loader.dataset)

    model_name = model.lower()
    model = build_model({"name": model, "num_classes": num_classes, "pretrained": False, "device": device})
    model = make_second_order_safe(model)
    model.eval()

    # Approx full-batch gradient g (\bar{g}) by averaging over several minibatches
    params = [p for p in model.parameters() if p.requires_grad]
    g_acc = torch.zeros(sum(p.numel() for p in params), device=device, dtype=params[0].dtype)
    loss_fn = nn.CrossEntropyLoss()

    for i, (x, y) in enumerate(train_loader):
        x, y = x.to(device), y.to(device)
        loss = loss_fn(model(x), y)
        grads = torch.autograd.grad(loss, params, retain_graph=False)
        g_acc += flatten_params(grads).detach()
        if i >= full_batch_estimate - 1:
            break

    g_bar = g_acc / (full_batch_estimate) # estimate of the full-batch gradient
    norm_g2 = float(torch.dot(g_bar, g_bar).item())

    # Estimate g^T H g using K minibatches
    hv_accumulated = torch.zeros_like(g_bar)
    iter_loader = iter(train_loader)
    batches_used = 0
    for _ in range(quad_form_samples):
        try:
            x, y = next(iter_loader)
        except StopIteration:
            iter_loader = iter(train_loader)
            x, y = next(iter_loader)
        x, y = x.to(device), y.to(device)
        model.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)

        grad_b = torch.autograd.grad(loss, params, create_graph=True)

        grad_b_flat = torch.cat([gi.reshape(-1) for gi in grad_b]) # flat gradient of the current batch
        hv_target = torch.dot(grad_b_flat, g_bar.detach())
        hv_b = torch.autograd.grad(hv_target, params, retain_graph=False)
        hv_accumulated += flatten_params(hv_b).detach()
        batches_used += 1
    assert batches_used > 0, "No batches were used to estimate gHg!"
    gHg = float(torch.dot(g_bar, hv_accumulated / batches_used).item())

    # Estimate tr(HC) using Hutchinson's method with per-example gradients

    trHC = estimate_trHC(loss_fn, model, train_loader, probes=trhc_probes, per_ex_batch=perex_batch)

    rows: list[tuple] = [("eta","expected_deltaL","empirical_mean","empirical_se", "repeats", "batch_size")]
    predicted_change_in_losses = []
    change_in_losses = []
    change_in_losses_sem = []
    for batch_size in ms:
        exp_dL = expected_deltaL(norm_g2, gHg, trHC, eta, batch_size, dataset_size)
        emp_mean, emp_std, samples = empirical_deltaL(loss_fn, model, eta, data_root, dataset, repeats, batch_size, test_loader=test_loader)
        rows.append((eta, exp_dL, emp_mean, emp_std, samples, batch_size))
        print(f"m={batch_size:g} theory={exp_dL:.4e} empirical={emp_mean:.4e} ± {emp_std / samples**0.5:.1e}")
        predicted_change_in_losses.append(exp_dL)
        change_in_losses.append(emp_mean)
        change_in_losses_sem.append(emp_std / samples**0.5)

        with open(run_dir/"deltaL_vs_eta.csv","w",newline="") as f:
            csv.writer(f).writerows(rows)
    
    set_plt_params(style='fast')
    plt.figure(figsize=(6,4), layout='constrained')
    plt.plot(ms, predicted_change_in_losses, marker='o', label='Predicted ΔL', color='steelblue')
    plt.plot(ms, change_in_losses, marker='x', label='Empirical ΔL', color='firebrick')
    plt.fill_between(ms, np.array(change_in_losses) - np.array(change_in_losses_sem),
                     np.array(change_in_losses) + np.array(change_in_losses_sem), alpha=0.5,
                     color='firebrick')
    plt.xscale('log')
    plt.yscale('symlog')
    plt.hlines(0, min(ms), max(ms), colors='k', linestyles='dashed')
    plt.xlim(min(ms), max(ms))
    plt.xlabel('Minibatch Size (m)')
    plt.ylabel('Change in Loss (ΔL)')
    plt.title('Change in Loss (ΔL) vs Minibatch Size (m)')
    plt.legend()
    make_axis_nice()
    plt.pause(1)
    pdb.set_trace()
    summary = {
        "norm_g2": norm_g2, "gHg": gHg, "trHC": trHC,
        "eta_star": eta_star(norm_g2, gHg, trHC, ms, dataset_size),
        "m": ms, "repeats": repeats, "eta": eta,
        "seed": seed, "trace_probes": trhc_probes,
        "perex_batch": perex_batch,
        "full_batch_estimate": full_batch_estimate,
        "model": model_name, "dataset": dataset,
    }

    (run_dir/"deltaL_summary.json").write_text(json.dumps(summary,indent=2))
    print("Saved outputs to", run_dir)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10","cifar100"])
    ap.add_argument("--data-root", default="./data/cifar")
    ap.add_argument("--model", default="resnet18", choices=["resnet18","resnet34"])
    ap.add_argument("--device", default="mps", choices=["cpu","cuda","mps"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ms", type=int, default=[2, 4, 8, 16, 32], help="SGD minibatch sizes") # 32, 64, 128
    ap.add_argument("--m", type=int, default=128, help="batch size for estimating tr(HC)")
    ap.add_argument("--repeats", type=int, default=200)
    ap.add_argument("--eta", type=float, nargs="+", default=1e-5)
    ap.add_argument("--trhc-probes", type=int, default=32)
    ap.add_argument("--perex-batch", type=int, default=64)
    ap.add_argument("--full-batch-estimate", type=int, default=50)
    ap.add_argument("--quad-form-samples", type=int, default=16)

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
        "ms": args.ms,
        "m": args.m,
        "repeats": args.repeats,
        "eta": args.eta,
        "trhc_probes": args.trhc_probes,
        "perex_batch": args.perex_batch,
        "full_batch_estimate": args.full_batch_estimate,
        "quad_form_samples": args.quad_form_samples,
    }

    deltaL_simulation(**simulation_arguments)


if __name__ == "__main__":
    main()