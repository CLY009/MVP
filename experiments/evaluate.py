from itertools import permutations
from MVP.main import (
    seeds,
    features,
    ordered,
    root,
    domain_prior,
    cross_system_ltr,
    llm_ranking,
    splice_rerank,
)
from MVP.oracle import labels, violations
from MVP.value_perturbation import boundary_value_order
from baselines import ndp, cp_detector, random_order
import pandas as pd
import numpy as np

schedules = {}


def arrange(target, option, rows, method, seed):
    key = (target, option, method, seed)
    if key not in schedules:
        if method == "NDP":
            ordered = ndp.ndp_ga_value_order(rows, se_type="pre", seed=seed)
        elif method == "CP-Detector":
            ordered = cp_detector.cpd_lp_value_order(rows)
        elif method == "Random":
            ordered = rows.sample(frac=1, random_state=seed)
        else:
            ordered = boundary_value_order(rows, seed=seed)
        schedules[key] = (
            ordered["Measurement time (s)"].to_numpy(),
            violations(ordered),
        )
    return schedules[key]


def evaluate(target, pairs, order, method, seed):
    schedule = method if method in ("NDP", "CP-Detector", "Random") else "MVP"
    elapsed = 0.0
    depths = []
    costs = []
    for position, option in enumerate(order, 1):
        times, violations = arrange(target, option, pairs[option], schedule, seed)
        for duration, found in zip(times, violations):
            elapsed += float(duration)
            if found:
                depths.append(position)
                costs.append(elapsed)
    return np.mean(depths), np.mean(costs) / 86400, depths, costs


def replay(ablation=False):
    for source, target in permutations(["HtmlRAG", "NaiveRAG", "LightRAG"], 2):
        train = features(source)
        test = features(target)
        options = test.Option.tolist()
        rows = pd.read_csv(
            root / "data" / target / "configuration_pairs.csv",
            low_memory=False,
            converters={"Value difference": float},
        )
        np.testing.assert_allclose(
            labels(rows).loc[options], test.Label, atol=1e-12, rtol=0
        )
        pairs = dict(list(rows.groupby("Option", sort=False)))
        prior = domain_prior.score(test)
        print(source, "=>", target, flush=True)
        for run, seed in enumerate(seeds):
            predictions = cross_system_ltr.predict(train, test, seed)
            judgments = llm_ranking.archived(options, target, run)
            orders = {
                "MVP": ordered(
                    options, llm_ranking.repair(prior, predictions, judgments)
                )
            }
            if ablation:
                random_prior = np.random.default_rng(seed + 17).random(len(test))
                orders["w/o prior"] = ordered(
                    options,
                    llm_ranking.repair(
                        random_prior,
                        predictions,
                        llm_ranking.archived(options, target, run, "w/o prior"),
                    ),
                )
                orders["w/o LLM"] = ordered(
                    options, splice_rerank(prior, predictions, np.ones(len(test), bool))
                )
                orders["w/o LTR"] = ordered(
                    options, llm_ranking.repair(prior, None, judgments)
                )
            else:
                orders.update(
                    {
                        "Random": random_order.order(options, seed),
                        "NDP": ndp.order(options, target),
                        "CP-Detector": cp_detector.order(options, seed),
                    }
                )
            for method, order in orders.items():
                d, t, depths, costs = evaluate(target, pairs, order, method, seed)
                yield [source, target, run, method, d, t], np.bincount(
                    depths, minlength=len(options) + 1
                ).cumsum(), np.asarray(costs) / 86400
