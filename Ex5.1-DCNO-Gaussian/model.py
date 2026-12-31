"""DeepONet and multi-stage model definitions for Example 5.1 MS-CoNO."""

from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    """Fully-connected network with sine activations and optional first-layer frequency scaling."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        hidden_size: int,
        depth: int,
        first_layer_freq: float = 1.0,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")
        self.first_layer_freq = float(first_layer_freq)
        self.layers = nn.ModuleList([nn.Linear(input_size, hidden_size)])
        for _ in range(depth - 1):
            self.layers.append(nn.Linear(hidden_size, hidden_size))
        self.output_layer = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for idx, layer in enumerate(self.layers):
            z = layer(x)
            if idx == 0 and self.first_layer_freq != 1.0:
                z = self.first_layer_freq * z
            x = torch.sin(z)
        return self.output_layer(x)


class DeepONet(nn.Module):
    """Unstacked DeepONet without output bias."""

    def __init__(self, branch: nn.Module, trunk: nn.Module) -> None:
        super().__init__()
        self.branch = branch
        self.trunk = trunk

    def forward(self, branch_input: torch.Tensor, trunk_input: torch.Tensor) -> torch.Tensor:
        return self.branch(branch_input) @ self.trunk(trunk_input).T


def init_weights(module: nn.Module) -> None:
    """Apply Xavier normal initialization to weights and zero initialization to biases."""
    if isinstance(module, nn.Linear):
        nn.init.xavier_normal_(module.weight)
        nn.init.zeros_(module.bias)


def set_seed(seed: int) -> None:
    """Set PyTorch RNG seeds and deterministic cuDNN flags."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_basis(
    base_width: int,
    depth: int,
    stage: int,
    init_device: torch.device,
    branch_input_dim: int,
    first_trunk_freq: float,
) -> tuple[DeepONet, dict]:
    """Construct and initialize the DeepONet basis for a given stage (1-indexed)."""
    width = base_width + 20 * (stage - 1)
    latent_dim = 120 + 20 * (stage - 1)
    branch = MLP(branch_input_dim, latent_dim, width, depth, first_layer_freq=1.0).to(
        device=init_device, dtype=torch.float32
    )
    branch.apply(init_weights)
    trunk = MLP(2, latent_dim, width, depth, first_layer_freq=first_trunk_freq).to(
        device=init_device, dtype=torch.float32
    )
    trunk.apply(init_weights)
    model = DeepONet(branch, trunk)
    config = {
        "stage": stage,
        "branch_input_dim": branch_input_dim,
        "trunk_input_dim": 2,
        "width": width,
        "latent_dim": latent_dim,
        "depth": depth,
        "first_trunk_freq": float(first_trunk_freq),
    }
    return model, config


def model_from_config(config: dict, device: torch.device) -> DeepONet:
    """Reconstruct a DeepONet from a saved stage config dictionary."""
    branch = MLP(
        input_size=config["branch_input_dim"],
        output_size=config["latent_dim"],
        hidden_size=config["width"],
        depth=config["depth"],
        first_layer_freq=1.0,
    )
    trunk = MLP(
        input_size=config.get("trunk_input_dim", 2),
        output_size=config["latent_dim"],
        hidden_size=config["width"],
        depth=config["depth"],
        first_layer_freq=config["first_trunk_freq"],
    )
    return DeepONet(branch, trunk).to(device=device, dtype=torch.float32)
