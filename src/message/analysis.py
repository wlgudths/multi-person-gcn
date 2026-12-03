import torch
from src.message.relation_messages import spatial_message


def analyze_m1(sample):
    x = torch.as_tensor(sample["x"], dtype=torch.float32)
    mask = torch.as_tensor(sample["person_mask"], dtype=torch.bool)

    features = spatial_message(x, mask, sample["layout"])

    pair_mask = features["pair_mask"]
    valid = features["person_mask"]
    unique_pairs = pair_mask.triu(diagonal=1)

    result = {
        "sample_id": sample["sample_id"],
        "label": sample["label"],
        "status": "ok" if pair_mask.any().item() else "empty",
        "frames": x.shape[1],
        "person_slots": x.shape[0],
        "valid_person_frames": int(valid.sum()),
        "directed_pair_frames": int(pair_mask.sum()),
        "undirected_pair_frames": int(unique_pairs.sum()),
        "frames_ge2": int((valid.sum(dim=1) >= 2).sum()),
        "frames_ge3": int((valid.sum(dim=1) >= 3).sum()),
    }

    return result, features