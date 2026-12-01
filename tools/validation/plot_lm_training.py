"""Plot the raw optimizer-step losses retained by the language-model reproduction runs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    runs = json.loads(args.record.read_text())["training"]
    titles = {"full": "WikiText-2 · full", "lora": "WikiText-2 · LoRA", "vision": "Beans · full"}
    modes = [mode for mode in titles if mode in runs and runs[mode]["steps"]]
    if not modes:
        parser.error("No measured training losses in record")
    fig, axes = plt.subplots(1, len(modes), figsize=(max(5.5, 3.7 * len(modes)), 3.2),
                             layout="constrained", squeeze=False)
    for ax, mode in zip(axes[0], modes, strict=True):
        points = runs[mode]["steps"]
        x = [point["step"] for point in points]
        ax.plot(x, [point["loss"] for point in points], color="#175d79", linewidth=1.6,
                marker="o", markersize=4)
        ticks = [value for value in x if value == x[0] or value == x[-1] or value % 5 == 0]
        ax.set(title=titles[mode], xlabel="Optimizer step", ylabel="Training loss", xticks=ticks)
        ax.grid(axis="y", alpha=0.23)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
