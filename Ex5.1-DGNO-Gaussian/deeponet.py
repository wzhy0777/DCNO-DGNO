"""DeepONet architecture with hard Dirichlet boundary enforcement for MS-GaNO (DGNO)."""
import torch
import torch.nn as nn
from torch.nn import functional as F

HALF_WIDTH = 16.0


class MLP(nn.Module):
    def __init__(self, input_size: int, output_size: int, hidden_size: int, depth: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(input_size, hidden_size))
        for _ in range(depth - 1):
            self.layers.append(nn.Linear(hidden_size, hidden_size))
        self.output_layer = nn.Linear(hidden_size, output_size)
        self.activation = torch.sin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = self.activation(layer(x))
        return self.output_layer(x)

    def values_and_gradient(self, points: torch.Tensor):
        values, derivative = self.features_and_gradient(points)
        return self.linear_and_gradient(self.output_layer, values, derivative)

    def features_and_gradient(self, points: torch.Tensor):
        first, *rest = self.layers
        phase = first(points)
        values = phase.sin()
        derivative = phase.cos().unsqueeze(0) * first.weight.T[:, None, :]
        for layer in rest:
            values, derivative = self.linear_and_gradient(layer, values, derivative)
            phase = values
            values = phase.sin()
            derivative = derivative * phase.cos()
        return values, derivative

    @staticmethod
    def linear_and_gradient(layer: nn.Linear, values: torch.Tensor, derivative: torch.Tensor):
        together = torch.cat((values.unsqueeze(0), derivative))
        transformed = F.linear(together.flatten(0, 1), layer.weight).reshape(
            3, values.shape[0], layer.out_features
        )
        return transformed[0] + layer.bias, transformed[1:]


class DeepONet(nn.Module):
    def __init__(self, branch: MLP, trunk: MLP) -> None:
        super().__init__()
        self.branch = branch
        self.trunk = trunk

    def forward(self, branch_input: torch.Tensor, trunk_input: torch.Tensor) -> torch.Tensor:
        wall, _ = boundary_factor(trunk_input)
        return (self.branch(branch_input) @ self.trunk(trunk_input).T) * wall

    def values_and_gradient(
        self,
        branch_input: torch.Tensor,
        trunk_input: torch.Tensor,
        wall: torch.Tensor,
        wall_gradient: torch.Tensor,
    ):
        branch = self.branch(branch_input)
        trunk, trunk_gradient = self.trunk.values_and_gradient(trunk_input)
        values = branch @ trunk.T
        derivative = branch @ trunk_gradient.transpose(-1, -2)
        return values * wall, derivative * wall + values * wall_gradient


def boundary_factor(points: torch.Tensor):
    """Exact homogeneous Dirichlet factor (I^2 - x^2)(I^2 - y^2) and its gradient."""
    x, y = points.T
    wall_x = (HALF_WIDTH + x) * (HALF_WIDTH - x)
    wall_y = (HALF_WIDTH + y) * (HALF_WIDTH - y)
    return wall_x * wall_y, torch.stack((-2 * x * wall_y, -2 * y * wall_x))[:, None]


def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def init_weights(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight)
        m.bias.data.fill_(0.0)
