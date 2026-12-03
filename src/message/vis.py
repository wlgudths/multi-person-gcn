import argparse
import pandas as pd
from pathlib import Path
from tabulate import tabulate
import matplotlib.pyplot as plt

METRIC = {
    "mean_distance": "M1-A Relative Distance",
    "mean_torso_alignment": "M1-B Torso Alignment",
    "mean_shoulder_alignment": "M1-B Shoulder Alignment",
    "mean_group_radius": "M1-C Group Radius",
}


def message_visualize(summary_path):
    df = pd.read_csv(summary_path)
    output = Path(summary_path).parent / "visualization"
    output.mkdir(exist_ok=True)

    valid = df[df["status"] == "ok"]

    counts = pd.crosstab(df["label"], df["status"])
    stats = valid.groupby("label")[list(METRIC)].agg(["count", "mean", "std", "median"])
    stats.columns = [f"{name}_{stat}" for name, stat in stats.columns]

    counts.join(stats, how="left").to_csv(output / "class_statistics.csv", encoding="utf-8-sig")

    labels = sorted(valid["label"].unique())

    for metric, title in METRIC.items():
        data = [valid.loc[valid["label"] == label, metric].dropna().values for label in labels]

        fig, ax = plt.subplots(figsize=(max(10, len(labels) * 0.6), 5))
        ax.boxplot(data, showfliers=False)

        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, rotation=90)
        ax.set_xlabel("Action Class")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)

        fig.tight_layout()
        fig.savefig(output / f"{metric}.png", dpi=200)
        plt.close(fig)

    report = pd.DataFrame(index=stats.index)
    report["Samples"] = valid.groupby("label").size()

    for metric, title in METRIC.items():
        report[f"{title} Mean"] = stats[f"{metric}_mean"]
        report[f"{title} Std"] = stats[f"{metric}_std"]

    print(f"\nOutput: {output}")
    print(tabulate(report.round(3), headers="keys", tablefmt="github"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True)
    args = parser.parse_args()

    message_visualize(args.summary)