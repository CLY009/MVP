import numpy as np


def order(options, seed):
    result = list(options)
    np.random.default_rng(seed + 1000003).shuffle(result)
    return result
