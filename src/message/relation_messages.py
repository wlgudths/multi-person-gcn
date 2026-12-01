import torch
from src.utils.normalization import normalize_vector, normalize_pair_position, normalize_group_position


JOINT_INDICES = {
    "ntu25": (4, 8, 12, 16),
    "coco17": (5, 6, 11, 12),
}

def spatial_message(x, person_mask, layout):
    eps = 1e-6
    ls, rs, lh, rh = JOINT_INDICES[layout]

    # x: [M, T, V, C]
    if layout == "coco17":
        x = x[..., :2]

    hip = (x[:, :, lh] + x[:, :, rh]) / 2
    shoulder = (x[:, :, ls] + x[:, :, rs]) / 2

    torso = shoulder - hip
    shoulder_axis = x[:, :, rs] - x[:, :, ls]

    torso_length = torch.linalg.vector_norm(torso, dim=-1)
    shoulder_length = torch.linalg.vector_norm(shoulder_axis, dim=-1)

    valid = person_mask.bool() & (torso_length > eps) & (shoulder_length > eps)

    p = hip.transpose(0, 1)
    length = torso_length.transpose(0, 1)
    valid = valid.transpose(0, 1)

    u = normalize_vector(torso).transpose(0, 1)
    w = normalize_vector(shoulder_axis).transpose(0, 1)

    # 상대 위치 및 거리
    delta = p[:, None, :, :] - p[:, :, None, :]
    delta = normalize_pair_position(delta, length)
    distance = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)

    # 상대 신체 방향
    orientation = torch.stack([
        (u[:, :, None, :] * u[:, None, :, :]).sum(dim=-1),
        (w[:, :, None, :] * w[:, None, :, :]).sum(dim=-1),
    ], dim=-1)

    # 집단 중심 기준 위치
    q = normalize_group_position(p, length, valid)

    m = p.shape[1]
    q_i = q[:, :, None, :].expand(-1, -1, m, -1)
    q_j = q[:, None, :, :].expand(-1, m, -1, -1)

    message = torch.cat([delta, distance, orientation, q_i, q_j], dim=-1)

    # 유효한 인물 쌍만 사용
    pair_mask = valid[:, :, None] & valid[:, None, :]
    pair_mask &= ~torch.eye(m, dtype=torch.bool, device=x.device).unsqueeze(0)

    message = message.masked_fill(~pair_mask.unsqueeze(-1), 0)

    return message, pair_mask








