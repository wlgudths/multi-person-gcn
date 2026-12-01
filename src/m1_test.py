import csv
import torch
from pathlib import Path

from utils.ntu_skeleton import read_skeleton, skeleton_to_array, select_bodies_by_motion
from message.relation_messages import spatial_message


index_path = Path("D:/데이터셋/NTU RGB+D 120 - Skeletons/ntu120_index.csv")

# NTU120의 2인 상호작용 클래스 A050 선택
with index_path.open("r", encoding="utf-8-sig") as f:
    sample = next(row for row in csv.DictReader(f) if int(row["action"]) == 50)

path = Path(sample["path"])
if not path.is_absolute():
    path = index_path.parent / path

skeleton = read_skeleton(path)
data, mask, body_ids = skeleton_to_array(skeleton)
data, mask, body_ids = select_bodies_by_motion(data, mask, body_ids, max_bodies=2)

message, pair_mask = spatial_message(
    torch.from_numpy(data),
    torch.from_numpy(mask),
    layout="ntu25"
)

print("Sample:", sample["sample_id"])
print("Skeleton:", data.shape)
print("Message:", message.shape)
print("Pair Mask:", pair_mask.shape)

valid_frames = torch.where(pair_mask[:, 0, 1])[0]

if len(valid_frames) > 0:
    t = valid_frames[len(valid_frames) // 2].item()

    print("Frame:", t)
    print("M1-A:", message[t, 0, 1, :4])
    print("M1-B:", message[t, 0, 1, 4:6])
    print("M1-C:", message[t, 0, 1, 6:])
    print("Pair Mask:", pair_mask[t])
else:
    print("두 인물이 동시에 유효한 프레임이 없습니다.")


# M1 계산 검증
assert torch.isfinite(message).all()
assert torch.all(message[~pair_mask] == 0)

valid = pair_mask[:, 0, 1]

# M1-A: 상대 좌표 반대칭, 거리 대칭
assert torch.allclose(message[valid, 0, 1, :3], -message[valid, 1, 0, :3], atol=1e-4)
assert torch.allclose(message[valid, 0, 1, 3], message[valid, 1, 0, 3], atol=1e-4)

# M1-B: 방향 유사도 대칭
assert torch.allclose(message[valid, 0, 1, 4:6], message[valid, 1, 0, 4:6], atol=1e-4)

# M1-C: 2인 관계에서는 M1-A와 중복
assert torch.allclose(message[valid, 0, 1, 6:9], -message[valid, 0, 1, :3] / 2, atol=1e-4)

print("M1 validation passed")
