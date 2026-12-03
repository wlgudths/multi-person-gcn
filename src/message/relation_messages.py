import torch
from src.utils.normalization import normalize_vector, normalize_pair_position, normalize_group_position


JOINT_INDICES = {
    "ntu25": (4, 8, 12, 16),
    "coco17": (5, 6, 11, 12),
}

# Message 1
def spatial_message(x, person_mask, layout):
    eps = 1e-6
    ls, rs, lh, rh = JOINT_INDICES[layout]
    dim = 2 if layout == "coco17" else 3
    coords = x[..., :dim]

    finite = torch.isfinite(coords[:, :, [ls, rs, lh, rh]]).all(dim=(-1, -2))
    coords = torch.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)

    hip = (coords[:, :, lh] + coords[:, :, rh]) / 2
    shoulder = (coords[:, :, ls] + coords[:, :, rs]) / 2

    torso = shoulder - hip
    shoulder_axis = coords[:, :, rs] - coords[:, :, ls]

    torso_length = torch.linalg.vector_norm(torso, dim=-1)
    shoulder_length = torch.linalg.vector_norm(shoulder_axis, dim=-1)

    valid = (person_mask.bool() & finite & (torso_length > eps) & (shoulder_length > eps)).transpose(0, 1)

    p = hip.transpose(0, 1)
    length = torso_length.transpose(0, 1)
    u = normalize_vector(torso).transpose(0, 1)
    w = normalize_vector(shoulder_axis).transpose(0, 1)

    # Message 1A : 상대 위치 및 거리
    delta = normalize_pair_position(p[:, None, :, :] - p[:, :, None, :], length)
    distance = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
    m1_a = torch.cat([delta, distance], dim=-1)

    # Message 1B : 신체 축 정렬 및 상대방의 방향
    direction = normalize_vector(delta)

    u_i, u_j = u[:, :, None, :], u[:, None, :, :]
    w_i, w_j = w[:, :, None, :], w[:, None, :, :]

    m1_b = torch.stack([
        (u_i * u_j).sum(-1),
        (w_i * w_j).sum(-1),
        (direction * u_i).sum(-1),
        (direction * w_i).sum(-1),
        (-direction * u_j).sum(-1),
        (-direction * w_j).sum(-1),
    ], dim=-1)

    # Message 1C : 집단 중심 기준 인물별 위치
    q = normalize_group_position(p, length, valid)

    m = p.shape[1]
    q_i = q[:, :, None, :].expand(-1, -1, m, -1)
    q_j = q[:, None, :, :].expand(-1, m, -1, -1)
    m1_c = torch.cat([q_i, q_j], dim=-1)

    pair_mask = valid[:, :, None] & valid[:, None, :]
    pair_mask &= ~torch.eye(m, dtype=torch.bool, device=x.device).unsqueeze(0)

    direction_mask = pair_mask & (distance[..., 0] > eps)

    count = valid.sum(dim=1).clamp_min(1)
    group_center = (p * valid.unsqueeze(-1)).sum(dim=1) / count.unsqueeze(-1)
    group_scale = (length * valid).sum(dim=1) / count

    return {
        "m1_a": m1_a.masked_fill(~pair_mask.unsqueeze(-1), 0),
        "m1_b": m1_b.masked_fill(~pair_mask.unsqueeze(-1), 0),
        "m1_c": m1_c.masked_fill(~pair_mask.unsqueeze(-1), 0),
        "pair_mask": pair_mask,
        "direction_mask": direction_mask,
        "person_mask": valid,
        "person_center": p.masked_fill(~valid.unsqueeze(-1), 0),
        "person_torso_axis": u.masked_fill(~valid.unsqueeze(-1), 0),
        "person_shoulder_axis": w.masked_fill(~valid.unsqueeze(-1), 0),
        "person_torso_length": length.masked_fill(~valid, 0),
        "person_group_position": q.masked_fill(~valid.unsqueeze(-1), 0),
        "group_center": group_center,
        "group_scale": group_scale,
    }