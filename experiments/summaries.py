from experiments.scott_knott import compute, export


def summarize(df, rqs):
    trials = df.to_dict("records")
    for i in rqs:
        export(compute(trials, i), i)
