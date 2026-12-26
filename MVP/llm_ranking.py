from pathlib import Path
import pandas as pd
import numpy as np
from MVP.score_fusion import _zscore, splice_rerank


def archived(options, target, run, method="MVP"):
    judgments = pd.read_csv(
        Path(__file__).resolve().parents[1] / "data/llm_judgments.csv"
    )
    return (
        judgments[
            (judgments.Target == target)
            & (judgments.Run == run)
            & (judgments.Method == method)
        ]
        .set_index("Option")
        .loc[options]
    )


def components(rows):
    mask = rows.Decision.eq("Repair").to_numpy()
    priority = rows["Priority score"].fillna(3).to_numpy(float)
    semantic = rows["Confidence level"].to_numpy(float) * _zscore(priority)
    return mask, semantic


def repair(initial, predictions, rows):
    mask, semantic = components(rows)
    score = semantic + _zscore(predictions) if predictions is not None else semantic
    return splice_rerank(initial, score, mask)


def parse(path, names):
    import json

    data = json.loads(path.read_text(encoding="utf-8-sig"))["judgments"]
    if sorted(x["param"] for x in data) != sorted(names):
        raise ValueError("Expected one judgment per option")
    records = []
    for x in data:
        flag = x["need_reorder"]
        u = x.get("llm_priority")
        c = float(x["confidence"])
        if (
            type(flag) != bool
            or not 0 <= c <= 1
            or (flag and (type(u) != int or not 1 <= u <= 5))
        ):
            raise ValueError(x["param"])
        records.append(
            [x["param"], "Repair" if flag else "Retain", u if flag else None, c]
        )
    return (
        pd.DataFrame(
            records,
            columns=["Option", "Decision", "Priority score", "Confidence level"],
        )
        .set_index("Option")
        .loc[names]
    )
