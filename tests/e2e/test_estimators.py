import math
import itertools
import pdb
import numpy as np
import torch
torch.set_default_dtype(torch.float32)


def make_logreg_toy(N=500, d=10, separable=False, seed=0):
    """
    Create a toy dataset for logistic regression.
    Args:
        N (int): Number of samples.
        d (int): Number of features.
        separable (bool): If True, create a linearly separable dataset.
        seed (int): Random seed for reproducibility.
    Returns:
        X (torch.Tensor): Feature matrix of shape (N, d).
        y (torch.Tensor): Labels of shape (N,).
    """
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(N, d, generator=g)
    w_true = torch.randn(d, generator=g)
    logits = X @ w_true + 0.1 * torch.randn(N, generator=g)
    if separable:
        logits = 3 * logits
    
    y = (logits > 0).to(X.dtype)

    return X, y

def sigmoid(z):
    return 1 / (1 + torch.exp(-z))

def loss_fn(X, y, w, b):
    z = X @ w + b
    return torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="mean")

def per_example_grads_hess_logreg(X, y, w, b):
    """
    Compute per-example gradients and Hessians for logistic regression.
    Args:
        X (torch.Tensor): Feature matrix of shape (N, d).
        y (torch.Tensor): Labels of shape (N,).
        w (torch.Tensor): Model parameters of shape (d,).
    Returns:
        grads (torch.Tensor): Gradients of shape (N, d).
        s (torch.Tensor): Hessian diagonal entries of shape (N,).
        xb (torch.Tensor): Augmented feature matrix of shape (N, d+1).
    """
    N, d = X.shape
    ones_vec = torch.ones((N, 1), device=X.device, dtype=X.dtype)
    Xb = torch.cat([X, ones_vec], dim=1)  # Shape: (N, d+1)
    z = X @ w + b
    p = sigmoid(z)
    residuals = (p - y).unsqueeze(1)  # Shape: (N, 1)
    grads = residuals * Xb
    s = (p * (1 - p)).unsqueeze(1)  # Shape: (N, 1)
    return grads, s, Xb

def exact_full_stats(X, y, w, b, m):
    gi, s, Xb = per_example_grads_hess_logreg(X, y, w, b)
    N, d = gi.shape
    g_bar = gi.mean(dim=0)  # Shape: (d,)
    H = (s * Xb).t() @ Xb / N  # Shape: (d, d)

    mu = gi.mean(dim=0, keepdim=True)  # Shape: (1, d)
    Sg = ((gi - mu).t() @ (gi - mu)) / (N - 1)  # Shape: (d, d)
    C = 1/m * (1 - m/N) * Sg  # Shape: (d, d)
    gHg = g_bar @ (H @ g_bar)
    trHC = torch.sum(H * C)
    return g_bar, H, C, gHg.item(), trHC.item()

def empirical_deltaL_at_theta(X, y, w, b, eta, m, K=200, seed=0):
    g = torch.Generator().manual_seed(seed)
    N = X.shape[0]
    deltas = []
    for _ in range(K):
        idx = torch.randperm(N, generator=g)[:m]
        xb, yb = X[idx], y[idx]
        # loss at theta
        z0 = xb @ w + b
        L0 = torch.nn.functional.binary_cross_entropy_with_logits(z0, yb, reduction="mean")
        # grad
        p = sigmoid(z0).detach()
        r = (p - yb).unsqueeze(1)
        grad_w = (r * xb).mean(0)
        grad_b = r.mean()
        # step
        w1 = w - eta * grad_w
        b1 = b - eta * grad_b
        # loss at theta - eta ĝ
        z1 = xb @ w1 + b1
        L1 = torch.nn.functional.binary_cross_entropy_with_logits(z1, yb, reduction="mean")
        deltas.append((L1 - L0).item())
    import numpy as np
    arr = np.array(deltas)
    return float(arr.mean()), float(arr.std(ddof=1)/math.sqrt(len(arr)))

def theory_deltaL(norm_g2, gHg, trHC, eta, m):
    # E[ΔL] ≈ -η ||g||^2 + (η^2/2) g^T H g + (η^2 / (2m)) tr(HC)  (note: our C already has the m-scaling baked in above)
    return -eta*norm_g2 + 0.5*(eta**2)*gHg + 0.5*(eta**2)*trHC


def run_toydata(N=1000, d=20):
    X, y = make_logreg_toy(N=N, d=d, seed=0)
    w = torch.zeros(X.shape[1])   # try near init and near optimum
    b = torch.tensor(0.0)
    m = 128
    g, H, C, gHg, trHC = exact_full_stats(X, y, w, b, m)
    norm_g2 = (g@g).item()

    relative_error = []
    for eta in [5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3]:
        th = theory_deltaL(norm_g2, gHg, trHC, eta, m)
        em, se = empirical_deltaL_at_theta(X, y, w, b, eta, m, K=400, seed=1)
        relative_error.append(abs(th - em) / abs(em))
        print(f"eta={eta:g}  theory={th:.4e}   emp={em:.4e} ± {se:.1e}")
    return relative_error

def generate_ground_truth_quadratic_form(N=1000, d=20):
    X, y = make_logreg_toy(N=N, d=d, seed=0)
    w = torch.zeros(X.shape[1], requires_grad=True)   # try near init and near optimum
    b = torch.tensor(0.0, requires_grad=True)
    m = 128
    gHg = exact_full_stats(X, y, w, b, m)[3]
    return X, y, w, b, gHg

def hvp(loss_fn, params, vec, X, y):
    """
    Hv where H is Hessian of loss_fn(params) (scalar mean loss).
    """
    for p in params: p.requires_grad_(True)
    L = loss_fn(X, y, *params)                      # must close over params & a fixed batch
    g = torch.autograd.grad(L, params, create_graph=True)
    # dot(g, vec)
    dot = torch.zeros((), dtype=g[0].dtype, device=g[0].device)
    off = 0
    for gi, pi in zip(g, params):
        n = pi.numel()
        dot = dot + (gi.reshape(-1) * vec[off:off+n]).sum()
        off += n
    Hv = torch.autograd.grad(dot, params, retain_graph=False)
    return torch.cat([h.reshape(-1) for h in Hv])  # flat

def estimate_quadratic_form(loss_function, params, X, y):
    L = loss_function(X, y, *params)
    grad = torch.autograd.grad(L, params, create_graph=True)
    g_flat = torch.cat([gi.view(-1) for gi in grad]).detach()
    Hv_flat = hvp(loss_function, params, g_flat, X, y)
    gHg_hat = (g_flat * Hv_flat).sum().item()
    return gHg_hat


def test_validity_of_theory():
    re = run_toydata()
    assert all(r < 0.2 for r in re), f"Relative errors too large: {re}"

def test_quadratic_form_estimator():
    X, y, w, b, gHg = generate_ground_truth_quadratic_form()
    gHg_hat = estimate_quadratic_form(loss_fn, [w, b], X, y)
    rel_error = abs(gHg - gHg_hat) / abs(gHg)
    print(f"Ground truth gHg={gHg:.4e}, estimate={gHg_hat:.4e}, rel error={rel_error:.2%}")
    assert rel_error < 1e-6, f"Relative error too large: {rel_error:.2e}"

def test_trHC_hutch_toy(dtype=torch.float32, device="cpu"):
    torch.manual_seed(0)
    N, d = 800, 20
    m = 512
    X = torch.randn(N, d, dtype=dtype, device=device)
    y = (X @ torch.randn(d, device=device) + 0.1*torch.randn(N, device=device) > 0).to(dtype)
    w = torch.zeros(d, dtype=dtype, device=device, requires_grad=True)
    b = torch.zeros((), dtype=dtype, device=device, requires_grad=True)
    params = [w, b]

    def loss_fn_batch(xb, yb):
        z = xb @ w + b
        return torch.nn.functional.binary_cross_entropy_with_logits(z, yb, reduction="mean")

    def loss_fn_all():
        return loss_fn_batch(X, y)

    # exact
    with torch.no_grad():
        ones = torch.ones(N, 1, dtype=dtype, device=device)
        Xb = torch.cat([X, ones], dim=1)
        z = X @ w + b; p = torch.sigmoid(z); r = (p - y).unsqueeze(1)
        gi = (r * Xb)
        gbar = gi.mean(0, keepdim=True)
        Sg = ((gi - gbar).T @ (gi - gbar)) / (N - 1)
        s  = (p*(1-p)).unsqueeze(1)
        H  = (s * Xb).T @ Xb / N
        Cm = (1/m) * Sg
        trHC_exact = float((H * Cm).sum())

    # build X from random minibatches of size m
    # simple sampler without replacement per batch (toy)
    idx = torch.randperm(N)
    B = 200
    G = []
    for _ in range(B):
        ib = torch.randint(0, N, (m,), device=device)  # i.i.d. with replacement
        xb, yb = X[ib], y[ib]
        Lb = loss_fn_batch(xb, yb)
        gb = torch.autograd.grad(Lb, [w, b], retain_graph=True, create_graph=False)
        g_flat = torch.cat([gb[0].reshape(-1), gb[1].reshape(-1)])
        G.append(g_flat)
    G = torch.stack(G, dim=0)
    Xmat = (G - G.mean(0, keepdim=True))

    # Hutchinson
    def hvp(v_flat):
        L = loss_fn_all()
        g = torch.autograd.grad(L, [w, b], create_graph=True)
        dot = (g[0].reshape(-1) @ v_flat[:d]) + g[1].reshape(-1) @ v_flat[d:]
        Hv = torch.autograd.grad(dot, [w, b])
        return torch.cat([Hv[0].reshape(-1), Hv[1].reshape(-1)])

    def hutch(X, R=32):
        B, P = X.shape
        vals = []
        for _ in range(R):
            z = torch.empty(P, device=X.device).bernoulli_(0.5).mul_(2).add_(-1)
            Cz = (X.T @ (X @ z)) / (B - 1)
            Hv = hvp(Cz)
            vals.append((z @ Hv).item())
        arr = np.array(vals, dtype=float)
        return float(arr.mean()), float(arr.std(ddof=1)/math.sqrt(R))

    est, se = hutch(Xmat, R=64)
    rel_err = abs(est - trHC_exact) / max(1e-12, abs(trHC_exact))
    assert rel_err < 0.05, (f"The relative error is too high! rel_err={rel_err:.3%}, SE≈{se:.2e}, exact={trHC_exact:.4e}, est={est:.4e}")

if __name__ == "__main__":
    
    # Test the validity of the theory on toy data
    test_validity_of_theory()

    # test the validity of the quadratic form estimator
    test_quadratic_form_estimator()

    # test the Hutchinson estimator on toy data
    test_trHC_hutch_toy()