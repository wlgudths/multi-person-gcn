import math
import torch
import torch.nn as nn


class RelationHead(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.mode = cfg["mode"]
        self.input_dim = cfg["input_dim"]
        self.hidden_dim = cfg["hidden_dim"]

        if self.mode not in ("dot", "bilinear"):
            raise ValueError(f"Unsupported relation mode: {self.mode}")

        self.projection = nn.Linear(self.input_dim, self.hidden_dim, bias=False)
        self.scale = math.sqrt(self.hidden_dim)
        self.bias = nn.Parameter(torch.zeros(1))

        