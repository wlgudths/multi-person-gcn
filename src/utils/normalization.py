import torch


def normalize_vector(v, eps=1e-6):
    length = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    return v / length.clamp_min(eps)

def normalize_pair_position(delta, length, eps=1e-6):
    scale = (length[:, :, None] + length[:, None, :]) / 2
    return delta / scale.clamp_min(eps).unsqueeze(-1)

def normalize_group_position(p, length, valid, eps=1e-6):
    count = valid.sum(dim=1, keepdim=True).clamp_min(1)

    center = ((p * valid.unsqueeze(-1)).sum(dim=1) / count)

    mean_length = ((length * valid).sum(dim=1, keepdim=True) / count)

    return ((p - center.unsqueeze(1)) / mean_length.clamp_min(eps).unsqueeze(-1))
