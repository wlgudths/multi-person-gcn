import torch
from src.message.relation_messages import spatial_message


def analyze_m1(sample):
    x = torch.as_tensor(sample["x"], dtype=torch.float32)
    mask = torch.as_tensor(sample["person_mask"], dtype=torch.bool)

    message, pair_mask = spatial_message(x, mask, sample["layout"])

    dim = 2 if sample["layout"] == "coco17" else 3

    result = {
        "sample_id": sample["sample_id"],
        "label": sample["label"],
        "status": "ok" if pair_mask.any().item() else "empty",
        "frames": x.shape[1],
        "persons": x.shape[0],
        "valid_pairs": int(pair_mask.sum().item()),
        "frames_ge3": int((pair_mask.any(-1).sum(-1) >= 3).sum().item()),
    }

    if pair_mask.any():
        result["mean_distance"] = message[..., dim][pair_mask].mean().item()
        result["mean_torso_alignment"] = message[..., dim + 1][pair_mask].mean().item()
        result["mean_shoulder_alignment"] = message[..., dim + 2][pair_mask].mean().item()

        q = message[..., dim + 3:2 * dim + 3]
        result["mean_group_radius"] = torch.linalg.vector_norm(q, dim=-1)[pair_mask].mean().item()

    return result, message, pair_mask