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

        if self.mode == "bilinear":
            self.relation_weight = nn.Parameter(torch.eye(self.hidden_dim))

    def forward(self, features, person_mask):
        z = self.projection(features)

        if self.mode == "dot":
            logits = z @ z.transpose(-1, -2)

        else:
            weight = (self.relation_weight + self.relation_weight.T) / 2
            logits = (z @ weight) @ z.transpose(-1, -2)

        logits = logits / self.scale + self.bias

        relation_mask = person_mask.unsqueeze(-1) & person_mask.unsqueeze(-2)
        self_mask = torch.eye(z.size(-2), dtype=torch.bool, device=z.device)
        relation_mask = relation_mask & ~self_mask

        return logits.masked_fill(~relation_mask, 0.0)