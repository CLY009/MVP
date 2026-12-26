from pathlib import Path
import numpy as np
import pandas as pd


def score(test):
    weights = pd.read_csv(Path(__file__).with_name("domain_prior.csv"))
    prior = np.zeros(len(test))
    for feature, coef in zip(weights.Feature, weights.Coefficient):
        prior += test[feature].to_numpy(float) * float(coef)
    return prior
