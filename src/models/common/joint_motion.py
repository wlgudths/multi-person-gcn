import torch
import torch.nn as nn

class JointMotionInput(nn.Module):
    def __init__(self, in_channels=6, hidden_dim=64):
        super().__init__()
        self.proj = nn.Linear(in_channels, hidden_dim)

    def forward(self, x):
        if x.ndim != 5:
            raise ValueError(f"Expected [N, M, T, V, C], got {x.shape}")

        motion = torch.zeros_like(x)
        motion[:, :, 1:] = x[:, :, 1:] - x[:, :, :-1]

        x = torch.cat([x, motion], dim=-1)
        x = self.proj(x)

        return x