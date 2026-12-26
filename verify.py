"""Check the paper tables with the Python standard library."""

import csv
import runpy
import json
from pathlib import Path
from statistics import mean, pstdev
from collections import Counter

root = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O.")


def read(path):
    with (root / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


runpy.run_path(str(root / "empirical_study/analysis.py"))


def combined(filename):
    for name in ("HtmlRAG", "NaiveRAG", "LightRAG"):
        for row in read("data/" + name + "/" + filename + ".csv"):
            yield dict(System=name, **row)


pairs = list(combined("configuration_pairs"))
features = list(combined("features"))
assert (len(features), len(pairs)) == (50, 35993)
key = lambda x: (x["System"], x["Option"])
total = Counter(map(key, pairs))
positive = Counter(key(x) for x in pairs if x["Violated oracle"])
assert len(total) == 50 and len(positive) == 46
assert sum(positive.values()) == 12138
for x in features:
    v = [float(i) for i in list(x.values())[2:-1]]
    assert len(v) == 60 and set(v) <= {0, 1} and sum(v[:6]) == sum(v[-4:]) == 1
    assert abs(float(x["Label"]) - positive[key(x)] / total[key(x)]) < 1e-12
for system, n, b, t in [
    ("HtmlRAG", 7959, 1248, 89.82),
    ("NaiveRAG", 5923, 866, 188.42),
    ("LightRAG", 22111, 10024, 227.35),
]:
    g = [x for x in pairs if x["System"] == system]
    assert len(g) == n and sum(bool(x["Violated oracle"]) for x in g) == b
    assert round(mean(float(x["Measurement time (s)"]) for x in g), 2) == t
print("All pair counts and 50 labels verified.")
trials = read("results/trials.csv")
assert len(trials) == 420
from experiments.scott_knott import compute


def row_key(x):
    return (x["Source"], x["Target"], x["Method"], x.get("Metric", ""))


for i in (1, 2, 3):
    rows = read(f"results/RQ{i}/summary.csv")
    expected = compute(trials, i)
    assert sorted(rows, key=row_key) == sorted(
        expected, key=row_key
    ), f"RQ{i} statistics or ranks differ"
    print(f"RQ{i} verified including Scott-Knott groups.")
time = json.loads((root / "results/RQ4/measurements.json").read_text())
for row in read("results/RQ4/summary.csv"):
    v = time[row["Component"]]
    assert (
        len(v) == int(row["Observations"])
        and round(mean(v), 2) == float(row["Mean"])
        and round(pstdev(v), 2) == float(row["Standard deviation"])
    )
case = read("results/case_study/ranking.csv")
assert len(case) == 23
assert [
    sum(int(x["Violating pairs"]) for x in case if int(x[k]) <= 8)
    for k in ["Domain prior rank", "Final rank"]
] == [3377, 4134]
for x in case:
    assert int(x["Violating pairs"]) == positive["LightRAG", x["Option"]]
print("RQ4 and case study verified.")
runpy.run_path(str(root / "MVP/oracle.py"), run_name="__main__")
