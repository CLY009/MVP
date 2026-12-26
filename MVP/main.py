from pathlib import Path
import sys, json

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import numpy as np
import pandas as pd
from MVP import domain_prior, cross_system_ltr, llm_ranking
from MVP.score_fusion import splice_rerank, _zscore

seeds = json.loads((root / "experiments/seeds.json").read_text())


def features(name):
    return pd.read_csv(root / "data" / name / "features.csv")


def ordered(options, scores):
    return [options[i] for i in np.argsort(-scores)]


def rank(source, target, run=0, prepare=False, judgments=None):
    if source == target:
        raise ValueError("Choose distinct systems")
    test = features(target).drop(columns=["Label"], errors="ignore")
    names = test.Option.tolist()
    prior = domain_prior.score(test)
    initial = ordered(names, prior)
    if prepare:
        profiles = json.loads(
            (root / "data" / target / "options.json").read_text(encoding="utf-8")
        )
        descriptors = pd.read_csv(root / "MVP/domain_prior.csv").set_index("Feature")
        items = []
        for p in initial:
            k = names.index(p)
            items.append(
                dict(
                    param=p,
                    **profiles[p],
                    features=test.drop(columns=["Option"])
                    .rename(columns=descriptors.Description.to_dict())
                    .iloc[k]
                    .to_dict(),
                    prior_contributions={
                        d.Description: float(d.Coefficient)
                        for feature, d in descriptors.iterrows()
                        if test.iloc[k][feature]
                    },
                    oracle_expectation_type=next(
                        c
                        for c in ("Quality", "Speedup", "Token", "Invariant")
                        if test.iloc[k][c]
                    ),
                    prior_rank=len(items) + 1,
                    prior_score=prior[k]
                )
            )
        return dict(
            prompt=(root / "prompts/ranking_prompt.txt").read_text(encoding="utf-8"),
            options=items,
        )
    if judgments:
        rows = llm_ranking.parse(judgments, names)
    else:
        rows = llm_ranking.archived(names, target, run)
    pred = cross_system_ltr.predict(features(source), test, seeds[run])
    mask, semantic = llm_ranking.components(rows)
    relevance = _zscore(pred)
    score = semantic + relevance
    final = ordered(names, splice_rerank(prior, score, mask))
    result = rows[["Decision", "Priority score", "Confidence level"]].copy()
    result.insert(0, "Domain prior rank", [initial.index(p) + 1 for p in names])
    for k, values in zip(
        ["Confidence-weighted LLM score", "Standardized LTR score", "Combined score"],
        [semantic, relevance, score],
    ):
        result[k] = np.where(mask, values, np.nan)
    result["Final rank"] = [final.index(p) + 1 for p in names]
    return result.loc[final]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prioritize the options of one target")
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--run", type=int, default=0, choices=range(len(seeds)))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--judgments", type=Path)
    args = parser.parse_args()
    result = rank(**vars(args))
    print(
        (
            json.dumps(result, indent=2, allow_nan=False)
            if args.prepare
            else result.to_csv(float_format="%.4f")
        ),
        end="",
    )
