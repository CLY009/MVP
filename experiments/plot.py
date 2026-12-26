"""Reconstruct the mean trajectories and population standard deviations."""

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parents[1] / "generated"
with np.load(out / "curves.npz") as archive:
    data = {tuple(k.split("|")): archive[k] for k in archive.files}
systems = ["HtmlRAG", "NaiveRAG", "LightRAG"]
for kind, rq, label in [
    ("depth", 1, "Options tested"),
    ("time", 2, "Measurement time (days)"),
]:
    fig, panels = plt.subplots(2, 3, figsize=(11, 5), sharey=True)
    for col, tgt in enumerate(systems):
        for row, src in enumerate(s for s in systems if s != tgt):
            ax = panels[row, col]
            runs = {
                (method, run): v
                for (s, t, run, method, k), v in data.items()
                if (s, t, k) == (src, tgt, kind)
            }
            grid = (
                np.arange(len(next(iter(runs.values()))))
                if rq == 1
                else np.linspace(0, max(v[-1] for v in runs.values()), 300)
            )
            for m in ["MVP", "NDP", "CP-Detector", "Random"]:
                lines = []
                for (method, run), v in runs.items():
                    if method != m:
                        continue
                    y = (
                        v / v[-1]
                        if rq == 1
                        else np.interp(grid, np.r_[0, v], np.linspace(0, 1, len(v) + 1))
                    )
                    lines.append(100 * y)
                avg, sd = np.mean(lines, axis=0), np.std(lines, axis=0)
                (line,) = ax.plot(grid, avg, label=m, lw=1.4)
                ax.fill_between(
                    grid,
                    np.maximum(0, avg - sd),
                    np.minimum(100, avg + sd),
                    color=line.get_color(),
                    alpha=0.18,
                )
            ax.set_title(src + " $\\Rightarrow$ " + tgt, fontsize=10)
            ax.grid(axis="y", alpha=0.25)
    fig.legend(
        *panels[0, 0].get_legend_handles_labels(),
        loc="upper center",
        ncol=4,
        frameon=False,
    )
    fig.supxlabel(label)
    fig.supylabel("Violating configuration pairs discovered (%)")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out / f"RQ{rq}.pdf")
    plt.close(fig)
