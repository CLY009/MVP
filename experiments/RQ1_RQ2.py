from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from experiments.evaluate import replay
import pandas as pd
import numpy as np

out = root / "generated"
out.mkdir(exist_ok=True)
ref = pd.read_csv(root / "results/trials.csv")
records = []
curves = {}
ablation = False
for row, y, t in replay(ablation):
    records.append(row)
    if not ablation:
        key = "|".join(map(str, row[:4]))
        curves[key + "|depth"] = y
        curves[key + "|time"] = t
if curves:
    np.savez_compressed(out / "curves.npz", **curves)
df = pd.DataFrame(records, columns=ref.columns)
df.to_csv(out / (Path(__file__).stem + ".csv"), index=False)
keys = list(df.columns[:4])
ref = ref[ref.Method.isin(df.Method.unique())]
pd.testing.assert_frame_equal(
    df.set_index(keys).sort_index(),
    ref.set_index(keys).sort_index(),
    rtol=1e-12,
    atol=1e-11,
)
print("All", len(df), "trials match.")
from experiments.summaries import summarize

summarize(df, [1, 2])
