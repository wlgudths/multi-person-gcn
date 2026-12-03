import pickle
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset


class VolleyballDataset(Dataset):
    def __init__(self, cfg):
        root = Path(cfg["root"])
        test_ids = set(cfg["test_video_ids"])

        self.samples = [
            {
                "sample_id": f"{p.parent.name}_{p.stem}",
                "path": p,
                "video_id": p.parent.name,
                "frame_id": p.stem,
            }
            for p in sorted((root / "joints").glob("*/*.pickle"))
            if int(p.parent.name) not in test_ids
        ]

        if not self.samples:
            raise ValueError(f"No Volleyball pose files in {root / 'joints'}")

        self.labels = {}

        for video_id in {s["video_id"] for s in self.samples}:
            path = root / "videos" / video_id / "annotations.txt"

            with path.open(encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2:
                        self.labels[(video_id, Path(parts[0]).stem)] = parts[1]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        row = self.samples[idx]

        with row["path"].open("rb") as f:
            frames = pickle.load(f)

        frame_ids = sorted(frames)
        x = np.stack([frames[t][..., :2] for t in frame_ids], axis=1).astype(np.float32)

        joints = x[:, :, [5, 6, 11, 12], :]
        mask = np.isfinite(joints).all(axis=(2, 3)) & (joints != 0).any(axis=-1).all(axis=-1)

        return {
            "sample_id": row["sample_id"],
            "label": self.labels[(row["video_id"], row["frame_id"])],
            "x": x,
            "person_mask": mask,
            "layout": "coco17",
            "frame_ids": frame_ids,
            "slot_ids": np.arange(x.shape[0]),
        }