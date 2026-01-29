import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import pdb
from matplotlib.colors import LogNorm

from src.PlottingTools.plotting_functions import set_plt_params, make_axis_nice


class Teacher(nn.Module):
    """Fixed (non-trainable) teacher network."""

    def __init__(self, dimensionality: int = 10):
        super().__init__()
        w = torch.randn((dimensionality, dimensionality))
        # match the reference impl: make teacher weights non-trainable buffers
        self.register_buffer("w", w)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return torch.tanh(X @ self.w)


class Student_J(nn.Module):
    """Full-rank baseline student (not used in main, kept for parity)."""

    def __init__(self, dimensionality: int = 10):
        super().__init__()
        self.w = nn.Parameter(torch.randn((dimensionality, dimensionality)))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return torch.tanh(X @ self.w)


class Student_UV(nn.Module):
    """Low-rank adaptor with both U and V trainable; base W fixed."""

    def __init__(self, dimensionality: int = 10, rank: int = 5):
        super().__init__()

        # base weights are fixed buffers (like the transformer script)
        w = torch.randn((dimensionality, dimensionality))
        self.register_buffer("w", w)

        # initialization scaled like reference (by sqrt(dim) / sqrt(rank))
        self.V = nn.Parameter(torch.randn((dimensionality, rank)) / (dimensionality ** 0.5))
        self.U = nn.Parameter(torch.randn((rank, dimensionality)) / (rank ** 0.5))

        self.optimizer = torch.optim.AdamW(self.parameters(), lr=1e-3)
        self.param_count = sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        # same nonlinearity-in-the-low-rank-path as your original
        return torch.tanh(X @ self.w + torch.tanh(X @ self.V) @ self.U)


class Student_U(nn.Module):
    """Only U trainable; base W and V fixed."""

    def __init__(self, dimensionality: int = 10, rank: int = 5):
        super().__init__()

        w = torch.randn((dimensionality, dimensionality))
        V = torch.randn((dimensionality, rank))
        self.register_buffer("w", w)
        self.register_buffer("V", V)

        self.U = nn.Parameter(torch.randn((rank, dimensionality)) / (rank ** 0.5))

        self.optimizer = torch.optim.AdamW(self.parameters(), lr=1e-3)
        self.param_count = sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return torch.tanh(X @ self.w + torch.tanh(X @ self.V) @ self.U)


class Student_V(nn.Module):
    """Only V trainable; base W and U fixed."""

    def __init__(self, dimensionality: int = 10, rank: int = 5):
        super().__init__()

        w = torch.randn((dimensionality, dimensionality))
        U = torch.randn((rank, dimensionality))
        self.register_buffer("w", w)
        self.register_buffer("U", U)

        self.V = nn.Parameter(torch.randn((dimensionality, rank)) / (dimensionality ** 0.5))

        self.optimizer = torch.optim.AdamW(self.parameters(), lr=1e-3)
        self.param_count = sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return torch.tanh(X @ self.w + torch.tanh(X @ self.V) @ self.U)


def main(
    ranks: list | None = None,
    dimensionality: int = 128,
    batch_size: int = 128,
    epochs: int = 5000,
    samples: int = 15,
    dataset_size: int = 2048,
    noise_std: float = 0.25,
    seed: int | None = 0,
    seeds: int = 5,
):
    """Bias/variance sweep for tanh MLP teacher/student.

    Changes vs your original:
      - base weights are buffers (fixed) and we copy full state_dict across samples
      - uncertainty is estimated across *seeds* (SEM), matching the transformer script
    """

    set_plt_params(style="fast", figsize=(6, 4))

    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    if ranks is None:
        ranks = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]

    # predictions stored like transformer impl: (rank, seed, sample, data, dim)
    prediction_uv = np.zeros((len(ranks), seeds, samples, dataset_size, dimensionality), dtype=np.float32)
    prediction_u = np.zeros((len(ranks), seeds, samples, dataset_size, dimensionality), dtype=np.float32)
    prediction_v = np.zeros((len(ranks), seeds, samples, dataset_size, dimensionality), dtype=np.float32)

    # keep last-seed losses for loss curves (same as transformer script pattern)
    losses = np.zeros((len(ranks), samples, epochs), dtype=np.float32)

    param_count_uv = None
    param_count_u = None
    param_count_v = None

    # We will compute bias/var against the last seed's y (as in your transformer file).
    # If you want seed-averaged teacher too, store y per seed and average at the end.
    y_ref = None

    for seed_i in range(seeds):
        torch.manual_seed(seed_i)
        np.random.seed(seed_i)

        teacher = Teacher(dimensionality=dimensionality)

        uv_students = {r: [Student_UV(dimensionality=dimensionality, rank=r) for _ in range(samples)] for r in ranks}
        u_students = {r: [Student_U(dimensionality=dimensionality, rank=r) for _ in range(samples)] for r in ranks}
        v_students = {r: [Student_V(dimensionality=dimensionality, rank=r) for _ in range(samples)] for r in ranks}

        X = torch.randn((dataset_size, dimensionality))
        y = teacher(X)
        y_ref = y.detach().cpu().numpy()

        if param_count_uv is None:
            param_count_uv = [student_list[0].param_count for _, student_list in uv_students.items()]
            param_count_u = [student_list[0].param_count for _, student_list in u_students.items()]
            param_count_v = [student_list[0].param_count for _, student_list in v_students.items()]

        # --- UV students ---
        for ridx, (rank, student_list) in enumerate(uv_students.items()):
            base_state = student_list[0].state_dict()

            for sidx, student in enumerate(student_list):
                student.load_state_dict(base_state)
                y_noisy = y + noise_std * torch.randn_like(y)

                for epoch in range(epochs):
                    tidx = np.random.randint(dataset_size, size=batch_size)
                    x_train = X[tidx]
                    y_train = y_noisy[tidx]

                    student.optimizer.zero_grad()
                    y_student = student(x_train)
                    loss = nn.MSELoss()(y_student, y_train)
                    loss.backward()
                    student.optimizer.step()

                    # only record losses from the final seed to keep memory reasonable
                    if seed_i == seeds - 1:
                        losses[ridx, sidx, epoch] = float(loss.item())

                prediction_uv[ridx, seed_i, sidx] = student(X).detach().cpu().numpy()

        # --- U-only students ---
        for ridx, (rank, student_list) in enumerate(u_students.items()):
            base_state = student_list[0].state_dict()

            for sidx, student in enumerate(student_list):
                student.load_state_dict(base_state)
                y_noisy = y + noise_std * torch.randn_like(y)

                for epoch in range(epochs):
                    tidx = np.random.randint(dataset_size, size=batch_size)
                    x_train = X[tidx]
                    y_train = y_noisy[tidx]

                    student.optimizer.zero_grad()
                    y_student = student(x_train)
                    loss = nn.MSELoss()(y_student, y_train)
                    loss.backward()
                    student.optimizer.step()

                    if seed_i == seeds - 1:
                        losses[ridx, sidx, epoch] = float(loss.item())

                prediction_u[ridx, seed_i, sidx] = student(X).detach().cpu().numpy()

        # --- V-only students ---
        for ridx, (rank, student_list) in enumerate(v_students.items()):
            base_state = student_list[0].state_dict()

            for sidx, student in enumerate(student_list):
                student.load_state_dict(base_state)
                y_noisy = y + noise_std * torch.randn_like(y)

                for epoch in range(epochs):
                    tidx = np.random.randint(dataset_size, size=batch_size)
                    x_train = X[tidx]
                    y_train = y_noisy[tidx]

                    student.optimizer.zero_grad()
                    y_student = student(x_train)
                    loss = nn.MSELoss()(y_student, y_train)
                    loss.backward()
                    student.optimizer.step()

                    if seed_i == seeds - 1:
                        losses[ridx, sidx, epoch] = float(loss.item())

                prediction_v[ridx, seed_i, sidx] = student(X).detach().cpu().numpy()

    # --- Bias/variance like transformer impl ---
    assert y_ref is not None

    # mean over samples for bias, variance across samples; then average over (data, dim)
    bias_uv = ((prediction_uv.mean(axis=2, keepdims=True) - y_ref) ** 2).mean(axis=(2, 3, 4))
    var_uv = ((prediction_uv - prediction_uv.mean(axis=2, keepdims=True)) ** 2).mean(axis=(2, 3, 4))

    bias_u = ((prediction_u.mean(axis=2, keepdims=True) - y_ref) ** 2).mean(axis=(2, 3, 4))
    var_u = ((prediction_u - prediction_u.mean(axis=2, keepdims=True)) ** 2).mean(axis=(2, 3, 4))

    bias_v = ((prediction_v.mean(axis=2, keepdims=True) - y_ref) ** 2).mean(axis=(2, 3, 4))
    var_v = ((prediction_v - prediction_v.mean(axis=2, keepdims=True)) ** 2).mean(axis=(2, 3, 4))

    # uncertainty across seeds: SEM
    bias_mean_uv = bias_uv.mean(axis=1)
    bias_std_uv = bias_uv.std(axis=1)
    bias_sem_uv = bias_std_uv / np.sqrt(seeds)

    var_mean_uv = var_uv.mean(axis=1)
    var_std_uv = var_uv.std(axis=1)
    var_sem_uv = var_std_uv / np.sqrt(seeds)

    bias_mean_u = bias_u.mean(axis=1)
    bias_std_u = bias_u.std(axis=1)
    bias_sem_u = bias_std_u / np.sqrt(seeds)

    var_mean_u = var_u.mean(axis=1)
    var_std_u = var_u.std(axis=1)
    var_sem_u = var_std_u / np.sqrt(seeds)

    bias_mean_v = bias_v.mean(axis=1)
    bias_std_v = bias_v.std(axis=1)
    bias_sem_v = bias_std_v / np.sqrt(seeds)

    var_mean_v = var_v.mean(axis=1)
    var_std_v = var_v.std(axis=1)
    var_sem_v = var_std_v / np.sqrt(seeds)

    # --- plots ---
    mean_losses = losses.mean(axis=1)
    std_losses = losses.std(axis=1)

    plt.figure()
    for ridx, rank in enumerate(ranks):
        plt.plot(mean_losses[ridx], label=f"Rank {rank}")
        plt.fill_between(
            np.arange(epochs),
            mean_losses[ridx] - std_losses[ridx],
            mean_losses[ridx] + std_losses[ridx],
            alpha=0.2,
        )
    plt.legend()
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    make_axis_nice(plt.gca())
    plt.pause(0.1)

    fig, ax = plt.subplots(figsize=(3, 3), constrained_layout=True)

    idx = np.argsort(var_mean_uv)
    ax.errorbar(var_mean_uv, bias_mean_uv, xerr=var_sem_uv, yerr=bias_sem_uv, fmt="d-.", label="Student UV")
    ax.fill_between(var_mean_uv[idx], (bias_mean_uv - bias_sem_uv)[idx], (bias_mean_uv + bias_sem_uv)[idx], alpha=0.2)

    idx = np.argsort(var_mean_u)
    ax.errorbar(var_mean_u, bias_mean_u, xerr=var_sem_u, yerr=bias_sem_u, fmt="d-.", label="Student U")
    ax.fill_between(var_mean_u[idx], (bias_mean_u - bias_sem_u)[idx], (bias_mean_u + bias_sem_u)[idx], alpha=0.2)

    idx = np.argsort(var_mean_v)
    ax.errorbar(var_mean_v, bias_mean_v, xerr=var_sem_v, yerr=bias_sem_v, fmt="d-.", label="Student V")
    ax.fill_between(var_mean_v[idx], (bias_mean_v - bias_sem_v)[idx], (bias_mean_v + bias_sem_v)[idx], alpha=0.2)

    ax.legend()
    ax.set_xlabel("Variance")
    ax.set_ylabel("Bias")
    ax.set_xscale("log")
    ax.set_yscale("log")
    make_axis_nice(ax)
    fig.savefig("mlp_pareto_single_bias_var", transparent=True)
    plt.pause(0.1)

    fig, ax = plt.subplots(figsize=(3, 3), constrained_layout=True)
    ax.scatter(var_mean_uv, bias_mean_uv, c=param_count_uv, cmap="viridis", label="Student UV", norm=LogNorm())
    ax.plot(var_mean_uv, bias_mean_uv, "k--", alpha=0.5)
    ax.scatter(var_mean_u, bias_mean_u, c=param_count_u, cmap="viridis", label="Student U", norm=LogNorm())
    ax.plot(var_mean_u, bias_mean_u, "k--", alpha=0.5)
    ax.scatter(var_mean_v, bias_mean_v, c=param_count_v, cmap="viridis", label="Student V", norm=LogNorm())
    ax.plot(var_mean_v, bias_mean_v, "k--", alpha=0.5)
    cbar = plt.colorbar(ax.collections[0], ax=ax)
    cbar.set_label("Number of Parameters")
    ax.set_xlabel("Variance")
    ax.set_ylabel("Bias")
    ax.set_xscale("log")
    ax.set_yscale("log")
    make_axis_nice(ax)
    fig.savefig("mlp_pareto_single_bias_var_paramcount", transparent=True)
    plt.pause(0.1)

    pdb.set_trace()


if __name__ == "__main__":
    main()
    pdb.set_trace()
