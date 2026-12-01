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
    output.mkdir(parents=True)
    shutil.copy2(cfg_path, output / "config.yaml")

    save_messages = config["output"]["save_messages"]
    if save_messages:
        (output / "features").mkdir()

    columns = [
        "sample_id", "label", "status", "frames", "persons",
        "valid_pairs", "frames_ge3", "mean_distance",
        "mean_torso_alignment", "mean_shoulder_alignment",
        "mean_group_radius", "feature_path", "error"
    ]

    counts = Counter()

    with (output / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()

        for idx in range(len(dataset)):
            sample = None

            try:
                sample = dataset[idx]
                result, message, pair_mask = analyze_m1(sample)

                if save_messages:
                    path = f"features/{idx:06d}.npz"
                    np.savez_compressed(
                        output / path,
                        message=message.numpy(),
                        pair_mask=pair_mask.numpy()
                    )
                    result["feature_path"] = path

            except Exception as e:
                result = {
                    "sample_id": sample["sample_id"] if sample else str(idx),
                    "status": "error",
                    "error": str(e)
                }

            writer.writerow(result)
            counts[result["status"]] += 1

            if (idx + 1) % 500 == 0:
                print(f"{idx + 1}/{len(dataset)}")

    print("Output:", output)
    print("Results:", dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    run(args.config)
