from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
out = root / "generated"
out.mkdir(exist_ok=True)

from MVP.main import rank
import pandas as pd

case = rank("HtmlRAG", "LightRAG", 4)
pairs = pd.read_csv(root / "data/LightRAG/configuration_pairs.csv", low_memory=False)
case["Violating pairs"] = pairs.groupby("Option")["Violated oracle"].count()
case["Share of violating pairs (%)"] = (
    100 * case["Violating pairs"] / case["Violating pairs"].sum()
)
case = case.round(4)
case["Share of violating pairs (%)"] = case["Share of violating pairs (%)"].round(2)
case.to_csv(out / "case_study.csv")
ref = pd.read_csv(root / "results/case_study/ranking.csv", index_col="Option")
pd.testing.assert_frame_equal(case, ref, check_dtype=False, atol=0.000051, rtol=0)
print(case[["Domain prior rank", "Final rank", "Violating pairs"]])
