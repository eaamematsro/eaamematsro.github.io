import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import pdb
from matplotlib.colors import LogNorm
from src.PlottingTools.plotting_functions import set_plt_params, make_axis_nice

class Teacher(nn.Module):
    def __init__(self, dimensionality: int = 10):
        super().__init__()

        self.w = torch.randn((dimensionality, dimensionality))

    def forward(self, X):
        return torch.tanh(X @ self.w)
    
class Student_J(nn.Module):
    def __init__(self, dimensionality: int = 10):
        super().__init__()

        self.w = torch.randn((dimensionality, dimensionality))

    def forward(self, X):
        return torch.tanh(X @ self.w)
    
class Student_UV(nn.Module):
    def __init__(self, dimensionality: int = 10, rank: int = 5):
        super().__init__()
        self.w = torch.randn((dimensionality, dimensionality), )
        self.V = nn.Parameter(torch.randn((dimensionality, rank)))
        self.U = nn.Parameter(torch.randn((rank, dimensionality)))

        self.optimizer = torch.optim.AdamW(self.parameters(), lr=1e-3)

        self.param_count = sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, X):
        # low_rank_w = self.V @ self.U
        # return torch.tanh(X @ self.w + X @ low_rank_w)
        return torch.tanh(X @ self.w + torch.tanh(X @ self.V) @ self.U)
    
class Student_U(nn.Module):
    def __init__(self, dimensionality: int = 10, rank: int = 5):
        super().__init__()
        self.w = torch.randn((dimensionality, dimensionality), )
        self.V = torch.randn((dimensionality, rank))
        self.U = nn.Parameter(torch.randn((rank, dimensionality)))

        self.optimizer = torch.optim.AdamW(self.parameters(), lr=1e-3)

        self.param_count = sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, X):
        # low_rank_w = self.V @ self.U
        # return torch.tanh(X @ self.w + X @ low_rank_w)
        return torch.tanh(X @ self.w + torch.tanh(X @ self.V) @ self.U)
    
class Student_V(nn.Module):
    def __init__(self, dimensionality: int = 10, rank: int = 5):
        super().__init__()
        self.w = torch.randn((dimensionality, dimensionality), )
        self.V = nn.Parameter(torch.randn((dimensionality, rank)))
        self.U = torch.randn((rank, dimensionality))

        self.optimizer = torch.optim.AdamW(self.parameters(), lr=1e-3)

        self.param_count = sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, X):
        # low_rank_w = self.V @ self.U
        # return torch.tanh(X @ self.w + X @ low_rank_w)
        return torch.tanh(X @ self.w + torch.tanh(X @ self.V) @ self.U)

    
def main(ranks: list = None, dimensionality: int = 128, batch_size: int = 16, epochs: int = 5000, samples: int = 25,
         dataset_size: int = 2048, noise_std: float = 0.25):
    
    set_plt_params(style='fast', figsize=(6, 4))

    if ranks is None:
        ranks = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    
    teacher = Teacher(dimensionality=dimensionality)
    
    uv_students = {r: [Student_UV(dimensionality=dimensionality, rank=r) for _ in range(samples)] for r in ranks}
    u_students = {r: [Student_U(dimensionality=dimensionality, rank=r) for _ in range(samples)] for r in ranks}
    v_students = {r: [Student_V(dimensionality=dimensionality, rank=r) for _ in range(samples)] for r in ranks}

    X = torch.randn((dataset_size, dimensionality))
    y = teacher(X)

    losses = np.zeros((len(ranks), samples, epochs))

    prediction_uv = np.zeros((len(ranks), samples, dataset_size, dimensionality))
    prediction_u = np.zeros((len(ranks), samples, dataset_size, dimensionality))
    prediction_v = np.zeros((len(ranks), samples, dataset_size, dimensionality))

    param_count_uv = [student_list[0].param_count for _, student_list in uv_students.items()]
    param_count_u = [student_list[0].param_count for _, student_list in u_students.items()]
    param_count_v = [student_list[0].param_count for _, student_list in v_students.items()]

    for ridx, (rank, student_list) in enumerate(uv_students.items()):
        w = student_list[0].w.detach().clone()
        for sidx, student in enumerate(student_list):
            student.w.data = w.clone()
            y_noisy = y + noise_std * torch.randn_like(y)

            for epoch in range(epochs):
                tidx = np.random.randint(dataset_size, size=batch_size)
                x_train = X[tidx]
                y_train = y_noisy[tidx]
                y_student = student(x_train)
            
                student.optimizer.zero_grad()

                loss = nn.MSELoss()(y_student, y_train)
                loss.backward()
                student.optimizer.step()
                losses[ridx, sidx, epoch] = loss.item()
            
            prediction_uv[ridx, sidx] = student(X).detach().numpy()

    for ridx, (rank, student_list) in enumerate(u_students.items()):
        w = student_list[0].w.detach().clone()
        for sidx, student in enumerate(student_list):
            student.w.data = w.clone()
            y_noisy = y + noise_std * torch.randn_like(y)

            for epoch in range(epochs):
                tidx = np.random.randint(dataset_size, size=batch_size)
                x_train = X[tidx]
                y_train = y_noisy[tidx]
                y_student = student(x_train)
            
                student.optimizer.zero_grad()

                loss = nn.MSELoss()(y_student, y_train)
                loss.backward()
                student.optimizer.step()
                losses[ridx, sidx, epoch] = loss.item()
            
            prediction_u[ridx, sidx] = student(X).detach().numpy()

    for ridx, (rank, student_list) in enumerate(v_students.items()):
        w = student_list[0].w.detach().clone()
        for sidx, student in enumerate(student_list):
            student.w.data = w.clone()
            y_noisy = y + noise_std * torch.randn_like(y)

            for epoch in range(epochs):
                tidx = np.random.randint(dataset_size, size=batch_size)
                x_train = X[tidx]
                y_train = y_noisy[tidx]
                y_student = student(x_train)
            
                student.optimizer.zero_grad()

                loss = nn.MSELoss()(y_student, y_train)
                loss.backward()
                student.optimizer.step()
                losses[ridx, sidx, epoch] = loss.item()
            
            prediction_v[ridx, sidx] = student(X).detach().numpy()

    y_np = y.detach().cpu().numpy()

    var_mean_uv = np.var(prediction_uv, axis=1).sum(-1).mean(axis=1)
    var_std_uv = np.var(prediction_uv, axis=1).sum(-1).std(axis=1) / np.sqrt(dataset_size)

    bias_mean_uv = ((prediction_uv.mean(axis=1) - y_np) **2).sum(axis=2).mean(axis=1)
    bias_std_uv = ((prediction_uv.mean(axis=1) - y_np) **2).sum(axis=2).std(axis=1) / np.sqrt(dataset_size)

    var_mean_u = np.var(prediction_u, axis=1).sum(-1).mean(axis=1)
    var_std_u = np.var(prediction_u, axis=1).sum(-1).std(axis=1) / np.sqrt(dataset_size)

    bias_mean_u = ((prediction_u.mean(axis=1) - y_np) **2).sum(axis=2).mean(axis=1)
    bias_std_u = ((prediction_u.mean(axis=1) - y_np) **2).sum(axis=2).std(axis=1) / np.sqrt(dataset_size)

    var_mean_v = np.var(prediction_v, axis=1).sum(-1).mean(axis=1)
    var_std_v = np.var(prediction_v, axis=1).sum(-1).std(axis=1) / np.sqrt(dataset_size)

    bias_mean_v = ((prediction_v.mean(axis=1) - y_np) **2).sum(axis=2).mean(axis=1)
    bias_std_v = ((prediction_v.mean(axis=1) - y_np) **2).sum(axis=2).std(axis=1) / np.sqrt(dataset_size)

    mean_losses = losses.mean(axis=1)
    std_losses = losses.std(axis=1)

    plt.figure()
    for ridx, rank in enumerate(ranks):
        plt.plot(mean_losses[ridx], label=f"Rank {rank}")
        plt.fill_between(np.arange(epochs), mean_losses[ridx]-std_losses[ridx], mean_losses[ridx]+std_losses[ridx], alpha=0.2)
    plt.legend()
    
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    make_axis_nice(plt.gca())
    plt.pause(.1)

    fig, ax = plt.subplots(figsize=(3, 3), constrained_layout=True)
    ax.errorbar(var_mean_uv, bias_mean_uv, xerr=var_std_uv, yerr=bias_std_uv, fmt='d-.', label='Student UV')
    ax.fill_between(var_mean_uv, bias_mean_uv - bias_std_uv, bias_mean_uv + bias_std_uv, alpha=0.2)
    ax.errorbar(var_mean_u, bias_mean_u, xerr=var_std_u, yerr=bias_std_u, fmt='d-.', label='Student U')
    ax.fill_between(var_mean_u, bias_mean_u - bias_std_u, bias_mean_u + bias_std_u, alpha=0.2)
    ax.errorbar(var_mean_v, bias_mean_v, xerr=var_std_v, yerr=bias_std_v, fmt='d-.', label='Student V')
    ax.fill_between(var_mean_v, bias_mean_v - bias_std_v, bias_mean_v + bias_std_v, alpha=0.2)
    ax.legend()
    ax.set_xlabel("Variance")
    ax.set_ylabel("Bias")
    ax.set_xscale("log")
    ax.set_yscale("log")
    fig.savefig("pareto_single_bias_var", transparent=True)
    make_axis_nice(ax)

    plt.pause(.1)

    fig, ax = plt.subplots(figsize=(3, 3), constrained_layout=True)
    ax.scatter(var_mean_uv, bias_mean_uv, c=param_count_uv, cmap='viridis', label='Student UV',
               norm=LogNorm())
    ax.plot(var_mean_uv, bias_mean_uv, 'k--', alpha=0.5)
    ax.scatter(var_mean_u, bias_mean_u, c=param_count_u, cmap='viridis', label='Student U',
               norm=LogNorm())
    ax.plot(var_mean_u, bias_mean_u, 'k--', alpha=0.5)
    ax.scatter(var_mean_v, bias_mean_v, c=param_count_v, cmap='viridis', label='Student V',
               norm=LogNorm())
    ax.plot(var_mean_v, bias_mean_v, 'k--', alpha=0.5)
    cbar = plt.colorbar(ax.collections[0], ax=ax)
    cbar.set_label('Number of Parameters')
    ax.set_xlabel("Variance")
    ax.set_ylabel("Bias")
    ax.set_xscale("log")
    ax.set_yscale("log")
    make_axis_nice(ax)
    fig.savefig("pareto_single_bias_var_paramcount", transparent=True)
    plt.pause(.1)
    pdb.set_trace()
    

if __name__ == "__main__":
    main()
    pdb.set_trace()