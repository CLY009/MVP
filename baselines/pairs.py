import pandas as pd
import numpy as np
from MVP.value_perturbation import _val_columns, _value_equal, boundary_value_order


def _unique_sorted_values(pairs: pd.DataFrame) -> list:
    if pairs.empty:
        return []
    vi_col, vj_col = _val_columns(pairs)
    vals = pd.concat([pairs[vi_col], pairs[vj_col]], ignore_index=True)
    num = pd.to_numeric(vals, errors="coerce")
    if num.notna().any():
        uniq = sorted({float(x) for x in num.dropna().tolist()})
        return uniq
    return sorted({str(x) for x in vals.astype(str).tolist()})


def _pair_key(a, b) -> tuple:
    sa, sb = (str(a), str(b))
    return (sa, sb) if sa <= sb else (sb, sa)


def _leftover_value_order(pairs: pd.DataFrame) -> pd.DataFrame:
    if pairs.empty:
        return pairs
    df = pairs.copy()
    if "Value difference" not in df.columns:
        return df
    return df.sort_values(["Value difference"], ascending=[False])


def _index_pairs_to_rows(
    pairs: pd.DataFrame, sample_list: list, index_pairs: list[tuple[int, int]]
) -> pd.DataFrame:
    if pairs.empty or not sample_list or (not index_pairs):
        return pairs
    vi_col, vj_col = _val_columns(pairs)
    df = pairs.copy()
    buckets: dict[tuple, list[int]] = {}
    for idx, row in df.iterrows():
        key = _pair_key(row[vi_col], row[vj_col])
        buckets.setdefault(key, []).append(idx)
    chosen: list[int] = []
    seen_idx: set[int] = set()
    for i, j in index_pairs:
        if i >= len(sample_list) or j >= len(sample_list):
            continue
        key = _pair_key(sample_list[i], sample_list[j])
        for idx in buckets.get(key, []):
            if idx not in seen_idx:
                chosen.append(idx)
                seen_idx.add(idx)
                break
    leftover = [idx for idx in df.index if idx not in seen_idx]
    if leftover:
        rest = _leftover_value_order(df.loc[leftover])
        chosen.extend(list(rest.index))
    return df.loc[chosen]
