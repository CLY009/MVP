"""Check published groups with the parametric Scott-Knott ESD split rule.
Reference https://github.com/cran/ScottKnottESD/blob/master/R/partition.R
Lower is better. Apply to raw trial values, and to six fold means for Mean rows.
No R runtime required. This is an independent Python implementation.
"""

from pathlib import Path
from statistics import mean, stdev, pstdev
import csv, math


def groups(samples):
    order = sorted(samples, key=lambda m: mean(samples[m]))

    def split(keys):
        if len(keys) == 1:
            return [keys]
        a, b = samples[keys[0]], samples[keys[-1]]
        assert len(a) == len(b)
        pooled = math.hypot(stdev(a), stdev(b)) / math.sqrt(2)
        gap = abs(mean(a) - mean(b))
        if gap == 0 or gap < 0.2 * pooled:
            return [keys]
        v = [mean(samples[m]) for m in keys]

        def ss(i):
            return i * (len(v) - i) * (mean(v[:i]) - mean(v[i:])) ** 2 / len(v)

        i = max(range(1, len(keys)), key=ss)
        return split(keys[:i]) + split(keys[i:])

    return {m: k for k, g in enumerate(split(order), 1) for m in g}


ROOT = Path(__file__).resolve().parents[1]
METRICS = ["Option efficiency", "Wall-clock time efficiency (days)"]
FOLDS = [
    (src, tgt)
    for tgt in ("HtmlRAG", "NaiveRAG", "LightRAG")
    for src in ("LightRAG", "HtmlRAG", "NaiveRAG")
    if src != tgt
]


def compute(trials, rq):
    methods = (
        ["MVP", "w/o prior", "w/o LLM", "w/o LTR"]
        if rq == 3
        else ["MVP", "NDP", "CP-Detector", "Random"]
    )
    metrics = METRICS if rq == 3 else [METRICS[rq - 1]]
    hist = {(m, k): [] for m in methods for k in metrics}
    means = {key: [] for key in hist}
    result = []
    for src, tgt in FOLDS + [("Mean", "")]:
        for k in metrics:
            digits = 2 if k == METRICS[0] else 3
            data = {}
            for m in methods:
                if src == "Mean":
                    data[m] = means[m, k]
                else:
                    rows = [
                        x
                        for x in trials
                        if (x["Source"], x["Target"], x["Method"]) == (src, tgt, m)
                    ]
                    if sorted(int(x["Run"]) for x in rows) != list(range(10)):
                        raise ValueError((src, tgt, m))
                    data[m] = [float(x[k]) for x in rows]
                    means[m, k].append(mean(data[m]))
            ranks = groups(data)
            for m in methods:
                if src != "Mean":
                    hist[m, k].append(ranks[m])
                row = dict(Source=src, Target=tgt, Method=m)
                if rq == 3:
                    row["Metric"] = k
                row["Mean"] = format(mean(data[m]), f".{digits}f")
                row["Standard deviation"] = format(pstdev(data[m]), f".{digits}f")
                row["Scott-Knott rank"] = str(ranks[m])
                row["Average Scott-Knott rank"] = (
                    format(mean(hist[m, k]), ".2f") if src == "Mean" else ""
                )
                result.append(row)
    return result


def export(rows, rq):
    folder = ROOT / "generated"
    folder.mkdir(exist_ok=True)
    with (folder / f"RQ{rq}_summary.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    with (ROOT / "results/trials.csv").open(encoding="utf8") as f:
        trials = list(csv.DictReader(f))
    for i in (1, 2, 3):
        export(compute(trials, i), i)
        print("Generated", f"RQ{i}_summary.csv")
