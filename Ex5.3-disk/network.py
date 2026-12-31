"""Sine DeepONet and Galerkin projection on the disk."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

RADIUS = 8.0
N_QUAD = 110
N_POD = 8
DEPTH = 4
WIDTH = 70
LATENT_DIM = 120


class MLP(nn.Module):
    def __init__(self, input_size, output_size, hidden_size):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Linear(input_size if i == 0 else hidden_size, hidden_size)
            for i in range(DEPTH)
        )
        self.output_layer = nn.Linear(hidden_size, output_size)
        # Keep the default random biases to break odd symmetry at initialization.
        for layer in [*self.layers, self.output_layer]:
            nn.init.xavier_normal_(layer.weight)

    def forward(self, x):
        for layer in self.layers:
            x = torch.sin(layer(x))
        return self.output_layer(x)

    def values_and_gradient(self, points):
        """Propagate both coordinate derivatives through the trunk."""
        first, *rest = self.layers
        phase = first(points)
        values = phase.sin()
        derivative = phase.cos().unsqueeze(0) * first.weight.T[:, None, :]
        for layer in rest:
            phase, derivative = self.linear_and_gradient(layer, values, derivative)
            values = phase.sin()
            derivative = derivative * phase.cos()
        return self.linear_and_gradient(self.output_layer, values, derivative)

    @staticmethod
    def linear_and_gradient(layer, values, derivative):
        together = torch.cat((values.unsqueeze(0), derivative))
        transformed = F.linear(together.flatten(0, 1), layer.weight).reshape(
            3, values.shape[0], layer.out_features
        )
        return transformed[0] + layer.bias, transformed[1:]


def quadrature(n=N_QUAD):
    nodes, weights = np.polynomial.legendre.leggauss(n)
    t = torch.as_tensor(nodes, dtype=torch.float32)
    w = torch.as_tensor(weights, dtype=torch.float32)
    x, y = torch.meshgrid(t, t, indexing="xy")
    r = (RADIUS / 2) * (1 + x)
    theta = math.pi * (1 + y)
    weights = torch.outer(w, w) * (RADIUS / 2) * math.pi * r
    points = torch.stack((r * theta.cos(), r * theta.sin()), dim=-1)
    return points.reshape(-1, 2), weights.flatten()


def wall(points):
    return RADIUS**2 - points.square().sum(1), -2 * points.T


def gaussian(points, sigma):
    var = sigma[:, None].square()
    return torch.exp(-points.square().sum(1) / (2 * var)) / (2 * math.pi * var)


class Basis(nn.Module):
    def __init__(self, stage):
        super().__init__()
        width = WIDTH + 20 * (stage - 1)
        p = LATENT_DIM + 20 * (stage - 1)
        self.branch = MLP(N_POD, p, width)
        self.trunk = MLP(2, p, width)

    def evaluate(self, z, points, boundary):
        b = self.branch(z)
        t, dt = self.trunk.values_and_gradient(points)
        h, dh = boundary
        raw = b @ t.T
        return raw * h, (b @ dt.transpose(1, 2)) * h + raw * dh[:, None, :]


def project(bases, source, weights):
    """Solve the normalized Galerkin system independently for each input."""
    values = torch.stack([v for v, _ in bases], 1)
    grad = torch.stack([g.permute(1, 0, 2) for _, g in bases], 1)
    a = (grad * weights.sqrt()).flatten(2)
    norm = a.norm(dim=-1)
    a = a / norm[:, :, None]
    gram = a @ a.transpose(1, 2)
    rhs = (values @ (weights * source).unsqueeze(-1)).squeeze(-1) / norm
    beta = torch.linalg.solve(gram, rhs.unsqueeze(-1)).squeeze(-1)
    coeff = beta / norm
    previous = torch.einsum("bs,bsdn->dbn", coeff, grad)
    return coeff, previous, gram
