import re
import torch
from pathlib import Path
from PIL import Image, ImageOps
from torchvision import transforms
from collections import defaultdict
from torch.utils.data import Dataset


class SocialCADDataset(Dataset):
    def __init__(self, cfg):
        self.cfg = cfg

        self.image_root = Path(cfg["image_root"])
        self.annotation_root = Path(cfg["annotation_root"])
        self.load_crops = cfg["load_crops"]
        self.crop_size = tuple(cfg["crop_size"])
        self.pad_color = tuple(cfg["pad_color"])

        self.samples = []

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg["mean"], std=cfg["std"])
        ])

        sequence_ids = cfg.get("sequence_ids")
        
        if sequence_ids is None:
            sequence_ids = range(1, 45)

        self.load_annotations(sequence_ids)

    def load_annotations(self, sequence_ids):
        for seq_id in sequence_ids:
            annotation_path = self.annotation_root / f"{seq_id}_annotations.txt"
            sequence_path = self.image_root / f"seq{seq_id:02d}"

            frame_images = self.load_frame_paths(sequence_path)
            frame_annotations = defaultdict(list)

            with annotation_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue

                    values = list(map(int, line.split()))

                    if len(values) != 9:
                        raise ValueError(f"Invalid annotation: {line}")

                    frame_id = values[0]
                    frame_annotations[frame_id].append(values)

            for frame_id, annotations in sorted(frame_annotations.items()):
                if frame_id not in frame_images:
                    raise FileNotFoundError(f"Missing image: seq{seq_id:02d}, frame {frame_id}")
                
                annotations.sort(key=lambda row: row[7])
                self.samples.append({
                    "sequence_id": seq_id,
                    "frame_id": frame_id,
                    "image_path": frame_images[frame_id],
                    "annotations": annotations
                })

    @staticmethod
    def load_frame_paths(sequence_path):
        frame_images = {}

        for path in sequence_path.iterdir():
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                continue

            match = re.search(r"(\d+)$", path.stem)
            if match is None:
                continue

            frame_id = int(match.group())
            if frame_id in frame_images:
                raise ValueError(f"Duplicate frame ID: {path}")

            frame_images[frame_id] = path

        return frame_images

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        annotations = sample["annotations"]

        with Image.open(sample["image_path"]) as image:
            width, height = image.size

            if self.load_crops:
                image = image.convert("RGB")

            bboxes = []
            crops = []
            track_ids = []
            group_ids = []

            for annotation in annotations:
                _, x1, y1, x2, y2, _, _, track_id, group_id = annotation

                # Image boundary clipping
                x1 = max(0, min(x1, width))
                y1 = max(0, min(y1, height))
                x2 = max(0, min(x2, width))
                y2 = max(0, min(y2, height))

                if x2 <= x1 or y2 <= y1:
                    raise ValueError(f"Invalid BBox: {annotation}")

                # Normalized BBox
                bboxes.append([x1 / width, y1 / height, x2 / width, y2 / height])

                track_ids.append(track_id)
                group_ids.append(group_id)

                if self.load_crops:
                    crop = image.crop((x1, y1, x2, y2))
                    
                    crop = ImageOps.pad(
                        crop,
                        (self.crop_size[1], self.crop_size[0]),
                        method=Image.Resampling.BILINEAR,
                        color=self.pad_color
                    )

                    crops.append(self.transform(crop))

        bbox = torch.tensor(bboxes, dtype=torch.float32)
        track_id = torch.tensor(track_ids, dtype=torch.long)
        group_id = torch.tensor(group_ids, dtype=torch.long)

        num_persons = len(track_ids)

        person_mask = torch.ones(num_persons, dtype=torch.bool)

        # Group Relation GT
        same_group = group_id[:, None] == group_id[None, :]

        valid_group = group_id > 0
        relation_mask = valid_group[:, None] & valid_group[None, :]
        relation_mask &= ~torch.eye(num_persons, dtype=torch.bool)

        relation_gt = (same_group & relation_mask).float()

        output = {
            "bbox": bbox.unsqueeze(0),
            "track_id": track_id.unsqueeze(0),
            "group_id": group_id.unsqueeze(0),
            "person_mask": person_mask.unsqueeze(0),
            "relation_gt": relation_gt.unsqueeze(0),
            "relation_mask": relation_mask.unsqueeze(0),
            "sequence_id": sample["sequence_id"],
            "frame_id": sample["frame_id"]
        }

        if self.load_crops:
            output["crops"] = torch.stack(crops).unsqueeze(0)

        return output

def collate_social_cad(batch):
    B = len(batch)
    T = batch[0]["bbox"].shape[0]
    M = max(sample["bbox"].shape[1] for sample in batch)

    output = {
        "bbox": torch.zeros(B, T, M, 4),
        "track_id": torch.full((B, T, M), -1, dtype=torch.long),
        "group_id": torch.full((B, T, M), -1, dtype=torch.long),
        "person_mask": torch.zeros(B, T, M, dtype=torch.bool),
        "relation_gt": torch.zeros(B, T, M, M),
        "relation_mask": torch.zeros(B, T, M, M, dtype=torch.bool),
        "sequence_id": torch.tensor([s["sequence_id"] for s in batch]),
        "frame_id": torch.tensor([s["frame_id"] for s in batch])
    }

    if "crops" in batch[0]:
        C, H, W = batch[0]["crops"].shape[-3:]
        output["crops"] = torch.zeros(B, T, M, C, H, W)

    for i, sample in enumerate(batch):

        m = sample["bbox"].shape[1]

        for key in ("bbox", "track_id", "group_id", "person_mask"):
            output[key][i, :, :m] = sample[key]

        for key in ("relation_gt", "relation_mask"):
            output[key][i, :, :m, :m] = sample[key]

        if "crops" in output:
            output["crops"][i, :, :m] = sample["crops"]

    return output