import csv
import yaml
import shutil
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import Counter
from src.message.analysis import analyze_m1
from src.dataset.volleyball import VolleyballDataset
from src.dataset.ntu120_interaction import NTU120InteractionDataset

DATASETS = {
    "ntu120_interaction": NTU120InteractionDataset,
    "volleyball": VolleyballDataset,
}


def run(cfg_path):
    with open(cfg_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    name = config["dataset"]["name"]
    dataset = DATASETS[name](config["dataset"])

    output = Path(config["output"]["root"]) / name / datetime.now().strftime("m1_%Y%m%d_%H%M%S_%f")
    features_dir = output / "features"
    features_dir.mkdir(parents=True)
    shutil.copy2(cfg_path, output / "config.yaml")

    columns = [
        "sample_id", "label", "status", "frames", "person_slots",
        "valid_person_frames", "directed_pair_frames", "undirected_pair_frames",
        "frames_ge2", "frames_ge3", "feature_path", "error"
    ]
    counts = Counter()

    with (output / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()

        for idx in range(len(dataset)):
            record = {"sample_id": str(idx), "status": "error"}

            try:
                sample = dataset[idx]
                record, features = analyze_m1(sample)
                filename = f"{idx:06d}.npz"

                arrays = {k: v.detach().cpu().numpy() for k, v in features.items()}

                arrays.update({
                    "skeleton": np.asarray(sample["x"], dtype=np.float32),
                    "input_person_mask": np.asarray(sample["person_mask"], dtype=bool),
                    "frame_ids": np.asarray(
                        sample.get("frame_ids", range(record["frames"])), dtype=np.int64
                    ),
                    "slot_ids": np.asarray([
                        str(v) for v in sample.get("slot_ids", range(record["person_slots"]))
                    ]),
                    "sample_id": np.asarray(str(sample["sample_id"])),
                    "label": np.asarray(str(sample["label"])),
                    "layout": np.asarray(sample["layout"]),
                })

                np.savez_compressed(features_dir / filename, **arrays)
                record["feature_path"] = f"features/{filename}"

            except Exception as exc:
                record["status"] = "error"
                record["error"] = str(exc)

            writer.writerow(record)
            counts[record["status"]] += 1

            if (idx + 1) % 500 == 0:
                print(f"{idx + 1}/{len(dataset)}")

    print("Output:", output)
    print("Results:", dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    run(args.config)
