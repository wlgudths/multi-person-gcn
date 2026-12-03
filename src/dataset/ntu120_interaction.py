import csv
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset
from src.dataset.loader import XSUB_TRAIN_SUBJECTS
from src.utils.ntu_skeleton import read_skeleton, skeleton_to_array, select_bodies_by_motion


class NTU120InteractionDataset(Dataset):
    def __init__(self, cfg):
        self.index_path = Path(cfg["index_path"]).resolve()
        self.protocol = cfg["protocol"]

        if self.protocol not in ("xsub", "xset"):
            raise ValueError(f"Unsupported protocol: {self.protocol}")

        with self.index_path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))

        interactions = set(range(50, 61)) | set(range(106, 121))
        self.samples = []

        for row in sorted(rows, key=lambda r: r["sample_id"]):
            if int(row["action"]) not in interactions:
                continue

            if self.protocol == "xsub":
                trainval = int(row["subject"]) in XSUB_TRAIN_SUBJECTS
            else:
                trainval = int(row["setup"]) % 2 == 0

            if trainval:
                self.samples.append(row)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        row = self.samples[idx]
        path = Path(row["path"])

        if not path.is_absolute():
            path = self.index_path.parent / path

        data, mask, ids = skeleton_to_array(read_skeleton(path))
        data, mask, ids = select_bodies_by_motion(data, mask, ids, max_bodies=2)

        return {
            "sample_id": row["sample_id"],
            "label": int(row["action"]),
            "x": data,
            "person_mask": mask,
            "layout": "ntu25",
            "frame_ids": np.arange(data.shape[1]),
            "slot_ids": ids,
        }        