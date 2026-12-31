"""Per-input Galerkin solves in the energy norm induced by kappa."""

import numpy as np
import torch


@torch.no_grad()
def prepare(model, x, q):
    h = torch.cat([model.features(block) for block in x.split(512)])
    return h, *model.trunk.spatial(q.points)


def energy_system(bases, q, part):
    """Normalize the weighted gradients and form their Gram matrix."""
    device = q.points.device
    metric = q.metric[part].to(device)
    gradients = torch.stack([h[part] @ g.T for h, _, g in bases], 1)
    gradients.mul_(metric[:, None])
    norm = gradients.norm(dim=2, keepdim=True)
    if not torch.all(norm > 0):
        raise ArithmeticError("Cannot normalize a basis function with zero or invalid energy.")
    gradients.div_(norm)
    gram = (gradients @ gradients.transpose(1, 2)).cpu()
    return gradients, norm, gram, metric


@torch.no_grad()
def train_projection(bases, q):
    """Return the weighted gradient of the previous solution for the weak residual."""
    device = q.points.device
    result = torch.empty_like(q.metric, device=device, dtype=torch.float32)
    for start in range(0, len(result), 96):
        part = slice(start, start + 96)
        grad, norm, gram, metric = energy_system(bases, q, part)
        rho = q.weighted_rho[part].to(device)
        # Contract the load before expanding on the grid to limit GPU memory.
        rhs = torch.stack([((rho @ v) * h[part]).sum(1) for h, v, _ in bases], 1)[:, :, None] / norm
        beta = torch.linalg.solve(gram, rhs.cpu()).to(device)
        result[part] = (beta.transpose(1, 2) @ grad).squeeze(1) * metric
        del grad
    return result


@torch.no_grad()
def errors(bases, q, target):
    """Solve all leading principal systems, one for each stage, in FP64."""
    device = q.points.device
    weights = torch.from_numpy(np.outer(q.weights_1d, q.weights_1d).ravel()).to(device)
    result = []
    for start in range(0, len(target), 48):
        part = slice(start, start + 48)
        grad, norm, gram, _ = energy_system(bases, q, part)
        del grad
        values = torch.stack([h[part] @ v.T for h, v, _ in bases], 1) / norm
        rhs = (values @ q.weighted_rho[part, :, None].to(device)).cpu()
        coeff = torch.zeros_like(gram)
        for j in range(1, len(bases) + 1):
            coeff[:, j - 1, :j] = torch.linalg.solve(gram[:, :j, :j], rhs[:, :j]).squeeze(-1)
        ref = torch.as_tensor(target[part], device=device)
        diff = coeff.to(device) @ values - ref[:, None]
        result.append(
            ((diff.square() @ weights) / (ref.square() @ weights)[:, None]).sqrt().cpu().numpy()
        )
    return np.concatenate(result).T
