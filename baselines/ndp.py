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


def order(options, target):
    p = pd.read_csv(Path(__file__).with_name("ndp_probabilities.csv"))
    probability = p[p.System == target].set_index("Option").Probability
    return sorted(options, key=lambda p: (-probability[p], p))


def _ndp_enumerate_depth(n: int, depth: str) -> list[tuple[int, int]]:
    if n < 2:
        return []
    if n == 2:
        return [(0, 1)]
    bound = max(n // 10, 1)
    out: list[tuple[int, int]] = []
    if depth == "pre":
        for i in range(bound):
            for j in range(n - bound, n):
                if i < j:
                    out.append((i, j))
    elif depth == "fur":
        mid_lo, mid_hi = (bound, n - bound)
        for i in range(bound):
            for j in range(mid_lo, mid_hi):
                if i < j:
                    out.append((i, j))
        for i in range(mid_lo, mid_hi):
            for j in range(n - bound, n):
                if i < j:
                    out.append((i, j))
    else:
        for i in range(n):
            for j in range(i + 1, n):
                out.append((i, j))
    return out


def _ndp_depth_chain(se_type: str) -> list[str]:
    s = (se_type or "pre").lower()
    if s == "pre":
        return ["pre", "fur", "comp"]
    if s == "fur":
        return ["fur", "comp"]
    return ["comp"]


def _ndp_ga_stochastic_index_pairs(
    n: int, se_type: str, rng: np.random.Generator
) -> list[tuple[int, int]]:
    if n < 2:
        return []
    if n == 2:
        return [(0, 1)]
    mutation_rate = 0.1
    crossover_rate = 0.9
    max_generations = 100
    bound = max(n // 10, 1)
    bound1 = bound - 1
    bound2 = bound
    bound3 = n - bound - 1
    bound4 = n - bound
    bound5 = n - 1

    def _norm(a: int, b: int) -> tuple[int, int]:
        return (a, b) if a < b else (b, a)

    def init_pop(depth: str) -> list[list[int]]:
        size1 = bound**2
        size2 = 2 * bound * (n - 2 * bound)
        size3 = n * (n - 1) // 2
        pop: list[list[int]] = []
        if depth == "pre":
            pop_size = min(size1, 10)
            guard = 0
            while len(pop) < pop_size and guard < pop_size * 50:
                guard += 1
                g1 = int(rng.integers(0, bound1 + 1))
                g2 = int(rng.integers(bound4, bound5 + 1))
                ind = [g1, g2]
                if ind not in pop:
                    pop.append(ind)
        elif depth == "fur":
            pop_size = min(10, max(size2, 1))
            guard = 0
            while len(pop) < pop_size and guard < pop_size * 80:
                guard += 1
                if rng.random() < 0.5:
                    g1 = int(rng.integers(0, bound1 + 1))
                    g2 = int(rng.integers(bound2, max(bound2, bound3) + 1))
                else:
                    g1 = int(rng.integers(bound2, max(bound2, bound3) + 1))
                    g2 = int(rng.integers(bound4, bound5 + 1))
                if g1 > g2:
                    g1, g2 = (g2, g1)
                if g1 == g2:
                    continue
                ind = [g1, g2]
                if ind not in pop:
                    pop.append(ind)
        else:
            pop_size = min(10, max(size3, 1))
            guard = 0
            while len(pop) < pop_size and guard < pop_size * 80:
                guard += 1
                g1 = int(rng.integers(0, bound5 + 1))
                g2 = int(rng.integers(0, bound5 + 1))
                while g1 == g2:
                    g2 = int(rng.integers(0, bound5 + 1))
                if g1 > g2:
                    g1, g2 = (g2, g1)
                ind = [g1, g2]
                if ind not in pop:
                    pop.append(ind)
        if not pop:
            cands = _ndp_enumerate_depth(n, depth) or [(0, n - 1)]
            pick = cands[int(rng.integers(0, len(cands)))]
            pop = [[pick[0], pick[1]]]
        return pop

    def mutate(individual: list[int], depth: str) -> list[int]:
        mut = [rng.random() < mutation_rate, rng.random() < mutation_rate]
        if not any(mut):
            return individual[:]
        for _ in range(40):
            out: list[int] = []
            for i, gene in enumerate(individual):
                if not mut[i]:
                    out.append(gene)
                    continue
                if depth == "pre":
                    if gene < individual[1]:
                        mg = int(rng.integers(0, bound1 + 1))
                    else:
                        mg = int(rng.integers(bound4, bound5 + 1))
                elif depth == "fur":
                    if len(out) == 0:
                        if rng.random() < 0.5:
                            mg = (
                                int(rng.integers(0, bound1 + 1))
                                if rng.random() < 0.5
                                else int(rng.integers(bound4, bound5 + 1))
                            )
                        else:
                            mg = int(rng.integers(bound2, max(bound2, bound3) + 1))
                    elif out[0] <= bound1 or out[0] >= bound4:
                        mg = int(rng.integers(bound2, max(bound2, bound3) + 1))
                    elif rng.random() < 0.5:
                        mg = int(rng.integers(0, bound1 + 1))
                    else:
                        mg = int(rng.integers(bound4, bound5 + 1))
                else:
                    mg = int(rng.integers(0, bound5 + 1))
                out.append(mg)
            if out[0] != out[1]:
                if out[0] > out[1]:
                    out[0], out[1] = (out[1], out[0])
                return out
        return individual[:]

    def crossover(p1: list[int], p2: list[int]) -> list[int]:
        for _ in range(40):
            child = [p1[i] if rng.random() < 0.5 else p2[i] for i in range(2)]
            if child[0] != child[1]:
                if child[0] > child[1]:
                    child[0], child[1] = (child[1], child[0])
                return child
        return p1[:]

    def rank_select(pop: list[list[int]]) -> list[int]:
        m = len(pop)
        total = m * (m + 1) / 2.0
        weights = np.array([i / total for i in range(1, m + 1)], dtype=float)
        idx = int(rng.choice(m, p=weights))
        return pop[idx][:]

    seen: set[tuple[int, int]] = set()
    order: list[tuple[int, int]] = []

    def record(ind: list[int]) -> None:
        key = _norm(int(ind[0]), int(ind[1]))
        if key[0] == key[1] or key in seen:
            return
        seen.add(key)
        order.append(key)

    chain = _ndp_depth_chain(se_type)
    depth = chain[0]
    population = init_pop(depth)
    for ind in population:
        record(ind)
    limit1 = bound**2
    limit2 = bound * (n - 2 * bound)
    limit3 = n * (n - 1) // 2
    depth_counts = {"pre": 0, "fur": 0, "comp": 0}
    for _gen in range(max_generations):
        if len(order) >= limit3:
            break
        if depth == "pre" and depth_counts["pre"] >= limit1:
            depth = "fur" if "fur" in chain else "comp"
            population = init_pop(depth)
            for ind in population:
                record(ind)
        elif depth == "fur" and depth_counts["fur"] >= max(limit2, 1):
            depth = "comp"
            population = init_pop(depth)
            for ind in population:
                record(ind)
        mutated_pop: list[list[int]] = []
        half = max(1, len(population) // 2)
        for _ in range(half):
            p1 = rank_select(population)
            p2 = rank_select(population)
            child = crossover(p1, p2) if rng.random() < crossover_rate else p1[:]
            child = mutate(child, depth)
            if child[0] > child[1]:
                child[0], child[1] = (child[1], child[0])
            mutated_pop.append(child)
            record(child)
            depth_counts[depth] = depth_counts.get(depth, 0) + 1
        if population and mutated_pop:
            total = len(population) * (len(population) + 1) / 2.0
            weights = np.array(
                [(len(population) - i) / total for i in range(1, len(population) + 1)],
                dtype=float,
            )
            weights = np.clip(weights, 1e-12, None)
            weights = weights / weights.sum()
            sel = int(rng.choice(len(population), p=weights))
            for cand in mutated_pop:
                if cand not in population:
                    population[sel] = cand
                    break
    for d in chain:
        for i, j in _ndp_enumerate_depth(n, d):
            key = _norm(i, j)
            if key not in seen:
                seen.add(key)
                order.append(key)
    if not order:
        order = [(0, i) for i in range(1, n)]
    return order


def ndp_ga_value_order(
    pairs: pd.DataFrame, se_type: str = "pre", seed: int | None = None
) -> pd.DataFrame:
    sample = _unique_sorted_values(pairs)
    if len(sample) < 2:
        return pairs
    n = len(sample)
    if seed is not None:
        rng = np.random.default_rng(int(seed))
        index_pairs = _ndp_ga_stochastic_index_pairs(n, se_type, rng)
        return _index_pairs_to_rows(pairs, sample, index_pairs)
    seen: set[tuple[int, int]] = set()
    index_pairs: list[tuple[int, int]] = []
    for depth in _ndp_depth_chain(se_type):
        for i, j in _ndp_enumerate_depth(n, depth):
            key = (i, j) if i < j else (j, i)
            if key in seen:
                continue
            seen.add(key)
            index_pairs.append(key)
    if not index_pairs:
        index_pairs = [(0, i) for i in range(1, n)]
    return _index_pairs_to_rows(pairs, sample, index_pairs)
