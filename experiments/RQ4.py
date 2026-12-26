from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
out = root / "generated"
out.mkdir(exist_ok=True)

import csv, json, statistics

folder = root / "results/RQ4"
measurements = json.loads((folder / "measurements.json").read_text())
with (folder / "summary.csv").open() as f:
    rows = list(csv.DictReader(f))
for r in rows:
    values = measurements[r["Component"]]
    stats = (
        len(values),
        round(statistics.mean(values), 2),
        round(statistics.pstdev(values), 2),
    )
    assert stats == tuple(float(x) for x in list(r.values())[2:])
    r.update(zip(list(r)[2:], stats))
    print(r["Component"], stats[1], "+/-", stats[2], r["Unit"])
with (out / "RQ4.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
