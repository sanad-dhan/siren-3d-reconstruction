import torch
import torch.nn as nn
import math

class SineLayer(nn.Module):
    def __init__(self, in_features, out_features, is_first=False, omega_0=30):
        super().__init__()
        self.omega_0 = omega_0
        self.linear = nn.Linear(in_features, out_features)
        self.is_first = is_first
        self.init_weights()

    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(
                    -1 / self.linear.in_features,
                    1 / self.linear.in_features)
            else:
                bound = math.sqrt(6 / self.linear.in_features) / self.omega_0
                self.linear.weight.uniform_(-bound, bound)

    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))

class DeepSiren(nn.Module):
    def __init__(self, latent_dim=256, hidden_dim=256, hidden_layers=4):
        super().__init__()

        self.latent_dim = latent_dim

        in_dim = latent_dim + 3   # concat z + xyz

        layers = [SineLayer(in_dim, hidden_dim, is_first=True)]

        for _ in range(hidden_layers):
            layers.append(SineLayer(hidden_dim, hidden_dim))

        final = nn.Linear(hidden_dim, 1)
        with torch.no_grad():
            bound = math.sqrt(6 / hidden_dim) / 30
            final.weight.uniform_(-bound, bound)

        layers.append(final)

        self.net = nn.Sequential(*layers)

    def forward(self, z, xyz):
        B = xyz.shape[0]
        z_expanded = z.unsqueeze(0).repeat(B, 1)  # expand latent for all points
        inp = torch.cat([z_expanded, xyz], dim=-1)
        return self.net(inp)
