"""Four-stage residual training for the 1D multiquadric potential."""
import math

import numpy as np
import torch
from scipy.io import loadmat

from deeponet import DeepONet, MLP, init_weights, set_seed

A_REFERENCE = np.float64(1e-4)
A = np.float32(A_REFERENCE)
STEPS = (8000, 8000, 8000, 14000)


def training_data(path):
    data = loadmat(path)
    beta = data["beta_vals"].astype(np.float32, copy=False).ravel()
    x = data["x"].astype(np.float32, copy=False).ravel()
    target = data["phi_results_all"].astype(np.float32, copy=False)
    if (np.float32(data["a"].item()) != A or beta.size != 96 or x.size != 201
            or target.shape != (96, 201)
            or not np.isfinite(target).all()):
        raise ValueError("Unexpected training data. Check the format against data/train.mat.")
    return beta, x, target


def make_model(j):
    width = 70 + 10 * j

    def network():
        return MLP(1, 120 + 10 * j, width, 4).apply(init_weights)

    return DeepONet(network(), network())


def optimize(model, b, x, target, steps):
    lr = torch.tensor(0.0008, dtype=torch.float32, device=b.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, fused=True)
    milestones = {steps * p // 100 for p in (55, 80, 92, 98)}
    for i in range(steps):
        if i in milestones:
            lr.mul_(0.2)
        optimizer.zero_grad(set_to_none=True)
        loss = (model(b, x) - target).square().mean()
        loss.backward()
        optimizer.step()
    model.eval()


def train(path, seed, steps=STEPS, *, device="cuda"):
    set_seed(seed)
    beta, x, target = training_data(path)
    b = torch.as_tensor(beta[:, None], dtype=torch.float32, device=device)
    points = torch.as_tensor(x[:, None], dtype=torch.float32, device=device)
    stages = []
    target = torch.as_tensor(target, dtype=torch.float32, device=device)
    current = torch.zeros_like(target)
    for j, count in enumerate(steps):
        residual = target - current
        residual_rms = residual.square().mean().sqrt()
        if residual_rms == 0.0:
            break
        scale = residual_rms.reciprocal()
        model = make_model(j).to(device)
        optimize(model, b, points, residual * scale, count)
        stages.append((scale, model))
        current = project(stages, b, points)
        rms = (current - target).square().mean().sqrt().item()
        if not math.isfinite(rms):
            raise ArithmeticError("Non-finite training residual")
        print(f"Stage {j+1}: {count} steps, training RMS {rms:.6e}", flush=True)
    return stages


@torch.no_grad()
def project(stages, beta, points):
    return sum(net(beta, points) / scale for scale, net in stages)
