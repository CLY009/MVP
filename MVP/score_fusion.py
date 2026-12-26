import numpy as np


def _zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if len(x) < 2 or float(np.std(x)) < 1e-12:
        return np.zeros_like(x)
    return (x - float(np.mean(x))) / (float(np.std(x)) + 1e-12)


def order_to_scores(order: np.ndarray, n: int) -> np.ndarray:
    scores = np.zeros(n, dtype=float)
    for rank, idx in enumerate(order):
        scores[int(idx)] = float(n - rank)
    return scores


def splice_rerank(prior: np.ndarray, local: np.ndarray, mask: np.ndarray) -> np.ndarray:
    prior = np.asarray(prior, dtype=float)
    local = np.asarray(local, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    n = len(prior)
    order = np.argsort(-prior)
    slots = [i for i, idx in enumerate(order) if mask[idx]]
    items = [idx for idx in order if mask[idx]]
    if len(items) >= 2:
        items_sorted = sorted(items, key=lambda i: -local[i])
        new_order = order.copy()
        for slot, idx in zip(slots, items_sorted):
            new_order[slot] = idx
        order = new_order
    return order_to_scores(order, n)
