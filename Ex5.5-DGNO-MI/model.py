"""Double-branch MIONet for the elliptic Dirichlet problem."""

import torch
from torch import nn
from torch.nn.functional import linear


class Branch(nn.Module):
    """Two sine hidden layers followed by a linear readout."""

    def __init__(self, c):
        super().__init__()
        self.first = nn.Linear(121, c.width)
        self.second = nn.Linear(c.width, c.width)
        self.readout = nn.Linear(c.width, c.rank)
        nn.init.xavier_normal_(self.first.weight)
        nn.init.xavier_normal_(self.second.weight)
        nn.init.xavier_normal_(self.readout.weight)
        # Retain the standard Linear hidden biases and start the readout at zero bias.
        nn.init.zeros_(self.readout.bias)

    def forward(self, x):
        return self.readout(self.second(self.first(x).sin()).sin())


class Trunk(nn.Module):
    """Only the first layer has a bias and a stage-dependent sine frequency."""

    def __init__(self, c, frequency):
        super().__init__()
        self.frequency = frequency
        self.first = nn.Linear(2, c.width)
        self.second = nn.Linear(c.width, c.width, bias=False)
        self.readout = nn.Linear(c.width, c.rank, bias=False)
        nn.init.xavier_uniform_(self.first.weight)
        nn.init.xavier_uniform_(self.second.weight)
        nn.init.xavier_normal_(self.readout.weight)

    def spatial(self, points):
        """Boundary-weighted features before readout, with rows of derivatives in x,y order."""
        z = 2 * points - 1
        jac = 2 * torch.eye(2, dtype=z.dtype, device=z.device)
        for layer, scale in ((self.first, self.frequency), (self.second, 1.0)):
            phase = scale * layer(z)
            jac = linear(jac, layer.weight) * (scale * phase.cos())[:, None, :]
            z = phase.sin()
        x, y = points.unbind(1)
        h = x * (1 - x) * y * (1 - y)
        dh = torch.stack([(1 - 2 * x) * y * (1 - y), x * (1 - x) * (1 - 2 * y)], dim=1)
        grad = dh[:, :, None] * z[:, None, :] + h[:, None, None] * jac
        return h[:, None] * z, grad.flatten(0, 1)


class MIONet(nn.Module):
    def __init__(self, c, stage):
        super().__init__()
        self.kappa_branch = Branch(c)
        self.rho_branch = Branch(c)
        self.trunk = Trunk(c, c.freq + (stage - 1) * c.growth)

    def branches(self, x):
        k, r = x.chunk(2, dim=1)
        return self.kappa_branch(k) * self.rho_branch(r)

    def features(self, sensors):
        # Contract the bias-free readout with the branches before evaluating the grid.
        return self.branches(sensors) @ self.trunk.readout.weight
