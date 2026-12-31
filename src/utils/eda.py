import csv
import torch
import argparse
from tqdm import tqdm
from pathlib import Path
from tabulate import tabulate
from src.utils import load_config
from src.dataset.cad import SocialCADDataset


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)

    return parser.parse_args()

def analyze_sequence(config, sequence_id):
    dataset_config = config["dataset"].copy()
    dataset_config["sequence_ids"] = [sequence_id]
    dataset_config["load_crops"] = False

    dataset = SocialCADDataset(dataset_config)

    stats = {
        "sequence_id": sequence_id,
        "frames": 0,
        "person_instances": 0,
        "max_people": 0,
        "total_groups": 0,
        "max_group_size": 0,
        "singleton_groups": 0,
        "multi_person_groups": 0,
        "positive_pairs": 0,
        "negative_pairs": 0,
        "positive_only_frames": 0,
        "negative_only_frames": 0,
        "mixed_frames": 0,
        "no_pair_frames": 0
    }

    for sample in dataset:
        person_mask = sample["person_mask"].bool()
        group_id = sample["group_id"]
        relation_gt = sample["relation_gt"]
        relation_mask = torch.triu(sample["relation_mask"].bool(), diagonal=1)

        for t in range(person_mask.size(0)):
            num_people = person_mask[t].sum().item()

            targets = relation_gt[t][relation_mask[t]]
            positive = (targets == 1).sum().item()
            negative = (targets == 0).sum().item()

            valid_group = person_mask[t] & (group_id[t] > 0)
            _, group_sizes = torch.unique(group_id[t][valid_group], return_counts=True)

            # Person Statistics
            stats["frames"] += 1
            stats["person_instances"] += num_people
            stats["max_people"] = max(stats["max_people"], num_people)

            # Group Statistics
            stats["total_groups"] += group_sizes.numel()
            stats["singleton_groups"] += (group_sizes == 1).sum().item()
            stats["multi_person_groups"] += (group_sizes > 1).sum().item()

            if group_sizes.numel() > 0:
                stats["max_group_size"] = max(stats["max_group_size"], group_sizes.max().item())

            # Pair Statistics
            stats["positive_pairs"] += positive
            stats["negative_pairs"] += negative

            # Frame Statistics
            if positive > 0 and negative > 0:
                stats["mixed_frames"] += 1
            elif positive > 0:
                stats["positive_only_frames"] += 1
            elif negative > 0:
                stats["negative_only_frames"] += 1
            else:
                stats["no_pair_frames"] += 1

    total_pairs = stats["positive_pairs"] + stats["negative_pairs"]

    stats["avg_people"] = stats["person_instances"] / max(stats["frames"], 1)
    stats["avg_groups"] = stats["total_groups"] / max(stats["frames"], 1)
    stats["total_pairs"] = total_pairs
    stats["positive_ratio"] = 100.0 * stats["positive_pairs"] / total_pairs if total_pairs else None

    return stats

def analyze_splits(config, results):
    dataset_config = config["dataset"]
    table = []

    for split in ("train", "val", "test"):
        sequence_ids = dataset_config.get(f"{split}_sequence_ids", [])
        rows = [row for row in results if row["sequence_id"] in sequence_ids]

        if not rows:
            continue

        frames = sum(row["frames"] for row in rows)
        positive = sum(row["positive_pairs"] for row in rows)
        negative = sum(row["negative_pairs"] for row in rows)

        total_pairs = positive + negative
        ratio = 100.0 * positive / total_pairs if total_pairs else None

        table.append([split, len(rows), frames, positive, negative, total_pairs, ratio])

    headers = ["Split", "Sequences", "Frames", "Positive", "Negative", "Total Pairs", "Positive (%)"]

    print("\n=== Split Statistics ===")
    print(tabulate(table, headers=headers, tablefmt="grid", floatfmt=".2f"))

def main():
    args = parse_args()
    config = load_config(args.config)

    results = []

    for sequence_id in tqdm(range(1, 45), desc="Social-CAD EDA"):
        results.append(analyze_sequence(config, sequence_id))

    print("\n=== Sequence Statistics ===")
    print(tabulate(results, headers="keys", tablefmt="grid", floatfmt=".2f"))

    analyze_splits(config, results)

    save_dir = Path(config["experiment"]["save_dir"]) / config["experiment"]["name"] / "eda"
    save_dir.mkdir(parents=True, exist_ok=True)

    with open(save_dir / "sequence_statistics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()