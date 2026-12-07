"""Success rate vs training step, four subplots, from results/results.csv.

    python plot_curves.py

Writes results/curves.png. Each task gets one subplot: BC with expert data and
BC with human data, averaged over the seeds present (shaded band = std across
seeds). The random-policy and expert-replay rows in the csv are drawn as
horizontal reference lines when they exist. A csv holding only the header is
reported as "nothing to plot yet" and exits without writing a figure -- the
script is safe to call before any run has finished.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import adroit_common as C


def read_rows(csv_path):
    return C.read_result_rows(csv_path)


def plot(rows: list[dict], out_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    frame = pd.DataFrame(rows)
    # A repeated run of the same task/data/seed/step appends another row
    # instead of overwriting; keep the newest row per key so the mean is
    # not weighted twice.
    frame = frame.drop_duplicates(subset=["task", "data", "seed", "step"], keep="last")
    bc = frame[frame["data"].isin(C.DATA_KINDS)]

    figure, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for axis, task in zip(axes.ravel(), C.TASKS):
        task_rows = bc[bc["task"] == task]
        for kind, colour in zip(C.DATA_KINDS, ("tab:blue", "tab:orange")):
            kind_rows = task_rows[task_rows["data"] == kind]
            if kind_rows.empty:
                continue
            stats = (kind_rows.groupby("step")["success_rate"]
                     .agg(["mean", "std", "count"]).reset_index())
            seeds = int(stats["count"].max())
            axis.plot(stats["step"], stats["mean"], marker="o", color=colour,
                      label=f"BC ({kind}), mean of {seeds} seed(s)")
            if stats["std"].fillna(0.0).max() > 0:
                spread = stats["std"].fillna(0.0)
                axis.fill_between(stats["step"], stats["mean"] - spread,
                                  stats["mean"] + spread, color=colour, alpha=0.15)

        for label, style in ((C.RANDOM_LABEL, "--"), (C.EXPERT_REPLAY_LABEL, ":")):
            reference = frame[(frame["task"] == task) & (frame["data"] == label)]
            if reference.empty:
                continue
            value = float(reference["success_rate"].mean())
            axis.axhline(value, linestyle=style, linewidth=1.2, color="dimgray",
                         label=f"{label.replace('_', ' ')} = {value:.3f}")

        axis.set_title(task)
        axis.set_xlabel("training step")
        axis.set_ylabel("success rate")
        axis.set_ylim(-0.05, 1.08)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8, loc="best")

    figure.suptitle("Adroit BC-MLP: success rate vs training step", fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=140)
    plt.close(figure)
    return out_path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Plot success rate curves from results.csv.",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--csv", default=str(C.DEFAULT_CSV))
    parser.add_argument("--out", default=str(C.RESULTS_DIR / "curves.png"))
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    rows = read_rows(args.csv)
    if not rows:
        print(f"{args.csv}: no result rows yet (header only or missing); nothing to plot.")
        print("Run a training or evaluation command before this; curves.png is not written.")
        return 0

    bc_rows = [row for row in rows if row["data"] in C.DATA_KINDS]
    skipped = len(rows) - len(bc_rows)
    path = plot(rows, Path(args.out))
    print(f"[plot] {path} written from {len(rows)} rows"
          f" ({len(bc_rows)} BC rows, {skipped} reference rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
