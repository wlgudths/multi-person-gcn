import argparse
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

B_CHANNELS = [
    "torso_alignment",
    "shoulder_alignment",
    "i_torso_direction",
    "i_shoulder_direction",
    "j_torso_direction",
    "j_shoulder_direction",
]


def plot_heatmap(values, mask, frame_ids, labels, path, title):
    if not mask.any():
        return

    data = np.where(mask, values, np.nan)
    t, n = data.shape

    fig, ax = plt.subplots(figsize=(max(10, n * 0.25), 6))
    img = ax.imshow(data, aspect="auto", origin="lower", interpolation="nearest")

    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=6)

    ticks = np.unique(np.linspace(0, t - 1, min(t, 8), dtype=int))
    ax.set_yticks(ticks)
    ax.set_yticklabels(frame_ids[ticks])

    ax.set_xlabel("Person Pair / Person Slot")
    ax.set_ylabel("Frame ID")
    ax.set_title(title)

    fig.colorbar(img, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_layout(q, valid, frame_id, path):
    dim = q.shape[-1]
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111, projection="3d" if dim == 3 else None)

    for i in np.flatnonzero(valid):
        if dim == 3:
            ax.scatter(*q[i])
            ax.text(*q[i], str(i))
        else:
            ax.scatter(q[i, 0], q[i, 1])
            ax.annotate(str(i), (q[i, 0], q[i, 1]))

    ax.set_xlabel("Group-relative X")
    ax.set_ylabel("Group-relative Y")
    if dim == 3:
        ax.set_zlabel("Group-relative Z")

    ax.set_title(f"Group Configuration | Frame {frame_id}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def visualize_sample(feature_path, output):
    output.mkdir(parents=True, exist_ok=True)

    with np.load(feature_path, allow_pickle=False) as data:
        a = data["m1_a"]
        b = data["m1_b"]
        q = data["person_group_position"]
        pair_mask = data["pair_mask"]
        person_mask = data["person_mask"]
        frame_ids = data["frame_ids"]
        direction_mask = data["direction_mask"]

    t, m = person_mask.shape
    dim = q.shape[-1]

    pairs = [(i, j) for i in range(m) for j in range(m)
             if i != j and pair_mask[:, i, j].any()]

    if pairs:
        labels = [f"{i}->{j}" for i, j in pairs]
        pm = np.stack([pair_mask[:, i, j] for i, j in pairs], axis=1)
        dm = np.stack([direction_mask[:, i, j] for i, j in pairs], axis=1)

        # M1-A: 상대 위치 및 거리
        names = ["relative_x", "relative_y", "relative_z"][:dim] + ["distance"]

        for k, name in enumerate(names):
            values = np.stack([a[:, i, j, k] for i, j in pairs], axis=1)
            plot_heatmap(values, pm, frame_ids, labels, output / f"m1_a_{name}.png", f"M1-A | {name}")

        # M1-B: 신체 방향 관계
        for k, name in enumerate(B_CHANNELS):
            values = np.stack([b[:, i, j, k] for i, j in pairs], axis=1)
            mask = pm if k < 2 else dm
            plot_heatmap(values, mask, frame_ids, labels, output / f"m1_b_{name}.png", f"M1-B | {name}")

    # M1-C: 인물별 집단 기준 위치
    for k, name in enumerate(["x", "y", "z"][:dim]):
        labels = [str(i) for i in range(m)]
        plot_heatmap(q[..., k], person_mask, frame_ids, labels,
                     output / f"m1_c_group_{name}.png", f"M1-C | Group {name}")

    valid_frames = np.flatnonzero(person_mask.any(axis=1))

    if len(valid_frames):
        selected = valid_frames[len(valid_frames) // 2]
        plot_layout(q[selected], person_mask[selected], frame_ids[selected], output / "m1_c_frame_layout.png")


def visualize_run(run_path):
    run_path = Path(run_path)
    features = sorted((run_path / "features").glob("*.npz"))
    output = run_path / "visualization"

    if not features:
        raise ValueError(f"No NPZ files found: {run_path / 'features'}")

    errors = []

    for idx, feature in enumerate(features, 1):
        try:
            visualize_sample(feature, output / feature.stem)
        except Exception as e:
            errors.append((feature.name, str(e)))

        if idx % 100 == 0 or idx == len(features):
            print(f"{idx}/{len(features)}")

    if errors:
        with (output / "errors.txt").open("w", encoding="utf-8") as f:
            for name, error in errors:
                f.write(f"{name}: {error}\n")

    print("Output:", output)
    print("Completed:", len(features) - len(errors))
    print("Errors:", len(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    args = parser.parse_args()

    visualize_run(args.run)
