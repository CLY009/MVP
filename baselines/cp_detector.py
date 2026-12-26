from pathlib import Path
import pandas as pd
import numpy as np
from baselines.pairs import (
    _unique_sorted_values,
    _index_pairs_to_rows,
    _leftover_value_order,
    _pair_key,
)
from MVP.value_perturbation import _val_columns, _value_equal, boundary_value_order


def order(options, seed):
    result = list(options)
    np.random.default_rng(seed).shuffle(result)
    return result


def cpd_lp_value_order(pairs: pd.DataFrame) -> pd.DataFrame:
    sample = _unique_sorted_values(pairs)
    if len(sample) < 2:
        return pairs
    index_pairs = [(0, i) for i in range(1, len(sample))]
    return _index_pairs_to_rows(pairs, sample, index_pairs)
