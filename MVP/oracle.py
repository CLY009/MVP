import re
from pathlib import Path
import csv


def violations(rows):
    return rows["Violated oracle"].notna().to_numpy()


def labels(rows):
    return rows.assign(hit=violations(rows)).groupby("Option").hit.mean()


def quality_rank(value):
    size = re.search(r"(\d+)\s*b\b", value.lower())
    if size:
        return int(size.group(1))
    return {"naive": 0, "local": 1, "global": 1, "hybrid": 2}.get(value.lower())


def decide(row, kind):
    if row["Execution complete"] == "No":
        return "Success"
    q, t, k = [float(row[key + " change (%)"]) for key in ("Quality", "Time", "Token")]
    if kind == "Speedup":
        return "Speedup" if t > 5 else ""
    if kind == "Token":
        return "Token" if k > 5 else ""
    if kind == "Quality":
        a, b = map(quality_rank, (row["Value 1"], row["Value 2"]))
        if a is None or b is None or a != b:
            # The recorded change already points toward the higher rank.
            return "Quality" if q < -5 else ""
    return "Invariant" if 1 + t / 100 > 3 or 1 - q / 100 > 3 else ""


def check(folder):
    with (folder / "features.csv").open(encoding="utf8") as f:
        kinds = {
            x["Option"]: next(
                k for k in ("Speedup", "Quality", "Token", "Invariant") if float(x[k])
            )
            for x in csv.DictReader(f)
        }
    with (folder / "configuration_pairs.csv").open(encoding="utf8") as f:
        for i, r in enumerate(csv.DictReader(f), 2):
            result = decide(r, kinds[r["Option"]])
            if result != r["Violated oracle"]:
                raise ValueError((folder.name, i, result, r["Violated oracle"]))
    print(folder.name, "oracle decisions verified")


if __name__ == "__main__":
    for p in (Path(__file__).resolve().parents[1] / "data").glob(
        "*/configuration_pairs.csv"
    ):
        check(p.parent)
