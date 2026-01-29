import math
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

        w_q = torch.randn((dimensionality, dimensionality))
        w_k = torch.randn((dimensionality, dimensionality))
        w_v = torch.randn((dimensionality, dimensionality))

        for name, param in zip(['w_q', 'w_k', 'w_v'], [w_q, w_k, w_v]):
            self.register_buffer(name, param)

    def forward(self, X):
        # X shape: (batch_size, seq_length, dimensionality)
        key = X @ self.w_k # Shape: (batch_size, seq_length, dimensionality)
        query = X @ self.w_q
        value = X @ self.w_v
        attn_scores = torch.softmax(query @ key.transpose(-1, -2) / math.sqrt(X.shape[2]), dim=-1)
        return (attn_scores @ value) # Shape: (batch_size, seq_length, dimensionality)
    
class Student_J(nn.Module):
    def __init__(self, dimensionality: int = 10):
        super().__init__()

        self.w = torch.randn((dimensionality, dimensionality))

    def forward(self, X):
        return torch.tanh(X @ self.w)
    
class Student_UV(nn.Module):
    def __init__(self, dimensionality: int = 10, rank: int = 5):
        super().__init__()
        
        w_q = torch.randn((dimensionality, dimensionality))
        w_k = torch.randn((dimensionality, dimensionality))
        w_v = torch.randn((dimensionality, dimensionality))

        for name, param in zip(['w_q', 'w_k', 'w_v'], [w_q, w_k, w_v]):
            self.register_buffer(name, param)

        self.V_q = nn.Parameter(torch.randn((dimensionality, rank)) / dimensionality ** 0.5)
        self.U_q = nn.Parameter(torch.randn((rank, dimensionality)) / rank ** 0.5)

        self.V_k = nn.Parameter(torch.randn((dimensionality, rank)) / dimensionality ** 0.5)
        self.U_k = nn.Parameter(torch.randn((rank, dimensionality)) / rank ** 0.5)

        self.V_v = nn.Parameter(torch.randn((dimensionality, rank)) / dimensionality ** 0.5)
        self.U_v = nn.Parameter(torch.randn((rank, dimensionality)) / rank ** 0.5)

        self.optimizer = torch.optim.AdamW(self.parameters(), lr=1e-3)

        self.param_count = sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, X):
        key = X @ self.w_k + torch.tanh(X @ self.V_k) @ self.U_k
        query = X @ self.w_q + torch.tanh(X @ self.V_q) @ self.U_q
        value = X @ self.w_v + torch.tanh(X @ self.V_v) @ self.U_v
        attn_scores = torch.softmax(query @ key.transpose(-1, -2) / math.sqrt(X.shape[2]), dim=-1)
        return (attn_scores @ value)


class Student_U(nn.Module):
    def __init__(self, dimensionality: int = 10, rank: int = 5):
        super().__init__()
        w_q = torch.randn((dimensionality, dimensionality))
        w_k = torch.randn((dimensionality, dimensionality))
        w_v = torch.randn((dimensionality, dimensionality))
        V_q = (torch.randn((dimensionality, rank)))
        V_k = (torch.randn((dimensionality, rank)))
        V_v = (torch.randn((dimensionality, rank)))

        self.U_q = nn.Parameter(torch.randn((rank, dimensionality)))

        self.U_k = nn.Parameter(torch.randn((rank, dimensionality)))

        self.U_v = nn.Parameter(torch.randn((rank, dimensionality)))

        for name, param in zip(['w_q', 'w_k', 'w_v', 'V_q', 'V_k', 'V_v'], [w_q, w_k, w_v, V_q, V_k, V_v]):
            self.register_buffer(name, param)

        self.optimizer = torch.optim.AdamW(self.parameters(), lr=1e-3)

        self.param_count = sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, X):
        key = X @ self.w_k + torch.tanh(X @ self.V_k) @ self.U_k
        query = X @ self.w_q + torch.tanh(X @ self.V_q) @ self.U_q
        value = X @ self.w_v + torch.tanh(X @ self.V_v) @ self.U_v
        attn_scores = torch.softmax(query @ key.transpose(-1, -2) / np.sqrt(X.shape[2]), dim=-1)
        return attn_scores @ value


class Student_V(nn.Module):
    def __init__(self, dimensionality: int = 10, rank: int = 5):
        super().__init__()
        w_q = torch.randn((dimensionality, dimensionality))
        w_k = torch.randn((dimensionality, dimensionality))
        w_v = torch.randn((dimensionality, dimensionality))

        U_q = (torch.randn((rank, dimensionality)))
        U_k = (torch.randn((rank, dimensionality)))
        U_v = (torch.randn((rank, dimensionality)))

        for name, param in zip(['w_q', 'w_k', 'w_v', 'U_q', 'U_k', 'U_v'], [w_q, w_k, w_v, U_q, U_k, U_v]):
            self.register_buffer(name, param)

        self.V_q = nn.Parameter(torch.randn((dimensionality, rank)))

        self.V_k = nn.Parameter(torch.randn((dimensionality, rank)))

        self.V_v = nn.Parameter(torch.randn((dimensionality, rank)))

        self.optimizer = torch.optim.AdamW(self.parameters(), lr=1e-3)

        self.param_count = sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, X):
        key = X @ self.w_k + torch.tanh(X @ self.V_k) @ self.U_k
        query = X @ self.w_q + torch.tanh(X @ self.V_q) @ self.U_q
        value = X @ self.w_v + torch.tanh(X @ self.V_v) @ self.U_v
        attn_scores = torch.softmax(query @ key.transpose(-1, -2) / np.sqrt(X.shape[2]), dim=-1)
        return attn_scores @ value

    
def main(ranks: list = None, dimensionality: int = 128, batch_size: int = 128, epochs: int = 15000, samples: int = 10,
         dataset_size: int = 4096, seq_length: int = 32, noise_std: float = 0.25, seed: int = 0, seeds: int = 5):
    
    set_plt_params(style='fast', figsize=(6, 4))

    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    if ranks is None:
        ranks = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]

        prediction_uv = np.zeros((len(ranks), seeds ,samples, dataset_size, seq_length, dimensionality))
        prediction_u = np.zeros((len(ranks), seeds ,samples, dataset_size, seq_length, dimensionality))
        prediction_v = np.zeros((len(ranks), seeds ,samples, dataset_size, seq_length, dimensionality))

    for seed in range(seeds):

        teacher = Teacher(dimensionality=dimensionality)
        
        uv_students = {r: [Student_UV(dimensionality=dimensionality, rank=r) for _ in range(samples)] for r in ranks}
        u_students = {r: [Student_U(dimensionality=dimensionality, rank=r) for _ in range(samples)] for r in ranks}
        v_students = {r: [Student_V(dimensionality=dimensionality, rank=r) for _ in range(samples)] for r in ranks}

        X = torch.randn((dataset_size, seq_length, dimensionality))
        y = teacher(X)

        losses = np.zeros((len(ranks), samples, epochs))

        param_count_uv = [student_list[0].param_count for _, student_list in uv_students.items()]
        param_count_u = [student_list[0].param_count for _, student_list in u_students.items()]
        param_count_v = [student_list[0].param_count for _, student_list in v_students.items()]


        for ridx, (rank, student_list) in enumerate(uv_students.items()):
            state_dict = student_list[0].state_dict()

            for sidx, student in enumerate(student_list):
                student.load_state_dict(state_dict)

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
                prediction_uv[ridx, seed, sidx] = student(X).detach().numpy()

        for ridx, (rank, student_list) in enumerate(u_students.items()):
            state_dict = student_list[0].state_dict()
            for sidx, student in enumerate(student_list):
                student.load_state_dict(state_dict)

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
                
                prediction_u[ridx, seed, sidx] = student(X).detach().numpy()

        for ridx, (rank, student_list) in enumerate(v_students.items()):
            state_dict = student_list[0].state_dict()

            for sidx, student in enumerate(student_list):
                student.load_state_dict(state_dict)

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
                
                prediction_v[ridx, seed, sidx] = student(X).detach().numpy()
    
  
    bias_uv = ((prediction_uv.mean(axis=2, keepdims=True) - y.numpy())**2).mean(axis=(2,3,4, 5))
    var_uv = ((prediction_uv - prediction_uv.mean(axis=2, keepdims=True))**2).mean(axis=(2,3,4,5))

    bias_u = ((prediction_u.mean(axis=2, keepdims=True) - y.numpy())**2).mean(axis=(2,3,4, 5))
    var_u = ((prediction_u - prediction_u.mean(axis=2, keepdims=True))**2).mean(axis=(2,3,4,5))

    bias_v = ((prediction_v.mean(axis=2, keepdims=True) - y.numpy())**2).mean(axis=(2,3,4, 5))
    var_v = ((prediction_v - prediction_v.mean(axis=2, keepdims=True))**2).mean(axis=(2,3,4,5))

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

    mean_losses = losses.mean(axis=1)
    std_losses = losses.std(axis=1)

    plt.figure()
    for ridx, rank in enumerate(ranks):
        plt.plot(mean_losses[ridx], label=f"Rank {rank}")
        plt.fill_between(np.arange(epochs), mean_losses[ridx]-std_losses[ridx],
                          mean_losses[ridx]+std_losses[ridx], alpha=0.2)
    plt.legend()
    
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    make_axis_nice(plt.gca())
    plt.pause(.1)

    fig, ax = plt.subplots(figsize=(3, 3), constrained_layout=True)
    idx = np.argsort(var_mean_uv)
    ax.errorbar(var_mean_uv, bias_mean_uv, xerr=var_sem_uv, yerr=bias_sem_uv, fmt='d-.', label='Student UV')
    ax.fill_between(var_mean_uv[idx], (bias_mean_uv - bias_sem_uv)[idx], (bias_mean_uv + bias_sem_uv)[idx], alpha=0.2)

    idx = np.argsort(var_mean_u)
    ax.errorbar(var_mean_u, bias_mean_u, xerr=var_sem_u, yerr=bias_sem_u, fmt='d-.', label='Student U')
    ax.fill_between(var_mean_u[idx], (bias_mean_u - bias_sem_u)[idx], (bias_mean_u + bias_sem_u)[idx], alpha=0.2)
    
    idx = np.argsort(var_mean_v)
    ax.errorbar(var_mean_v, bias_mean_v, xerr=var_sem_v, yerr=bias_sem_v, fmt='d-.', label='Student V')
    ax.fill_between(var_mean_v[idx], (bias_mean_v - bias_sem_v)[idx], (bias_mean_v + bias_sem_v)[idx], alpha=0.2)
    ax.legend()
    ax.set_xlabel("Variance")
    ax.set_ylabel("Bias")
    ax.set_xscale("log")
    ax.set_yscale("log")
    fig.savefig("transformer_pareto_single_bias_var", transparent=True)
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
    fig.savefig("transformer_pareto_single_bias_var_paramcount", transparent=True)
    plt.pause(.1)
    pdb.set_trace()
    

if __name__ == "__main__":
    main()
    pdb.set_trace()