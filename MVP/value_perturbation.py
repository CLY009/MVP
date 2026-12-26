from __future__ import annotations
import numpy as np
import pandas as pd


def _val_columns(pairs: pd.DataFrame) -> tuple[str, str]:
    if "Value 1" in pairs.columns:
        return ("Value 1", "Value 2")
    return ("val_high", "val_low")


def _value_equal(a, b, tol: float = 1e-09) -> bool:
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return str(a) == str(b)


def boundary_value_order(pairs: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    if pairs.empty:
        return pairs
    vi_col, vj_col = _val_columns(pairs)
    df = pairs.copy()
    all_vals = pd.concat([df[vi_col], df[vj_col]], ignore_index=True)
    numeric = pd.to_numeric(all_vals, errors="coerce")
    if numeric.notna().any():
        vmin, vmax = (numeric.min(), numeric.max())
    else:
        as_str = all_vals.astype(str)
        vmin, vmax = (as_str.min(), as_str.max())

    def boundary_score(row: pd.Series) -> int:
        vi, vj = (row[vi_col], row[vj_col])
        score = 0
        if _value_equal(vi, vmin) or _value_equal(vj, vmin):
            score += 1
        if _value_equal(vi, vmax) or _value_equal(vj, vmax):
            score += 1
        return score

    df["_boundary"] = df.apply(boundary_score, axis=1)
    df["_ord"] = np.random.default_rng(seed).permutation(len(df))
    return df.sort_values(
        ["_boundary", "_ord"], ascending=[False, True], kind="mergesort"
    ).drop(columns=["_boundary", "_ord"])
