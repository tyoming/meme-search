import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy import stats

from .evaluation import PER_QUERY_FIELDS
from .formats import read_tsv, write_tsv


STATS_FIELDS = (
    'comparison', 'candidate', 'baseline', 'primary', 'n', 'wins', 'ties', 'losses',
    'mean_delta_ndcg_at_10', 'ci_lower', 'ci_upper', 'ci_level', 'permutation_method',
    'sign_assignments', 'p_permutation', 'bonferroni_factor', 'p_adjusted',
    'p_paired_t', 'p_wilcoxon', 'alpha', 'reject',
)
DELTA_FIELDS = ('comparison', 'query_id', 'query_type', 'candidate_ndcg', 'baseline_ndcg', 'delta')
SLICE_FIELDS = ('comparison', 'query_type', 'n', 'mean_delta_ndcg_at_10', 'wins', 'ties', 'losses')


def permutation_test(deltas, seed=20260605, permutations=100000):
    active = np.array([value for value in deltas if value != 0.0], dtype=float)
    if not len(active):
        return 1.0, 'exact', 1
    observed = abs(math.fsum(active))
    tolerance = math.fsum(abs(active)) * 1e-14
    threshold = observed - tolerance
    if len(active) <= 16:
        assignments = 2**len(active)
        extreme = sum(
            abs(math.fsum(sign * value for sign, value in zip(signs, active))) >= threshold
            for signs in product((-1, 1), repeat=len(active))
        )
        return extreme / assignments, 'exact', assignments

    rng = np.random.default_rng(seed)
    extreme = 0
    for offset in range(0, permutations, 4096):
        size = min(4096, permutations - offset)
        signs = 1 - 2 * rng.integers(0, 2, (size, len(active)), dtype=np.int8)
        extreme += int(np.count_nonzero(np.abs(signs @ active) >= threshold))
    return (extreme + 1) / (permutations + 1), 'monte_carlo', permutations


def diagnostics(deltas, primary, level=0.95):
    average = mean(deltas)
    n = len(deltas)
    if n < 2:
        return None, None, None, None
    error = stdev(deltas) / math.sqrt(n)
    critical = stats.t.ppf((1 + level) / 2, n - 1)
    lower, upper = average - critical * error, average + critical * error
    if not primary:
        return lower, upper, None, None
    p_t = 2 * stats.t.sf(abs(average / error), n - 1) if error else float(average == 0)
    nonzero = [value for value in deltas if value != 0.0]
    p_wilcoxon = stats.wilcoxon(nonzero, alternative='two-sided').pvalue if nonzero else 1.0
    return lower, upper, p_t, p_wilcoxon


def signs_count(values):
    return (sum(value > 0 for value in values), values.count(0.0), sum(value < 0 for value in values))


def load_scores(path, split):
    scores = defaultdict(dict)
    query_types = {}
    for row in read_tsv(path, PER_QUERY_FIELDS):
        system, query_id, query_type, row_split, ndcg = row[:5]
        if row_split != split:
            continue
        value = float(ndcg)
        if not 0 <= value <= 1 + 1e-12 or query_id in scores[system]:
            raise ValueError(f'invalid or duplicate nDCG for {system}/{query_id}')
        if query_types.setdefault(query_id, query_type) != query_type:
            raise ValueError(f'inconsistent query type for {query_id}')
        scores[system][query_id] = value
    return scores, query_types


def compare(metrics, spec, split, output):
    scores, query_types = load_scores(metrics, split)
    settings = spec['statistics']
    definitions = spec['comparisons']
    if sum(bool(pair.get('primary')) for pair in definitions) != 1:
        raise ValueError('exactly one comparison must be marked primary')
    if len({pair['name'] for pair in definitions}) != len(definitions):
        raise ValueError('comparison names must be unique')
    seed = int(settings['seed'])
    permutations = int(settings['permutations'])
    alpha = float(settings['alpha'])
    if permutations < 1 or not 0 < alpha < 1:
        raise ValueError('expected positive permutations and 0 < alpha < 1')

    missing = sorted({pair[key] for pair in definitions for key in ('candidate', 'baseline')} - set(scores))
    if missing:
        raise ValueError(f'systems not present in {split} split: {", ".join(missing)}')

    rows = []
    delta_rows = []
    slice_rows = []
    for pair in definitions:
        name, candidate, baseline = (pair[key] for key in ('name', 'candidate', 'baseline'))
        if scores[candidate].keys() != scores[baseline].keys() or set(scores[candidate]) != set(query_types):
            raise ValueError(f'{name}: comparisons must contain all the same queries')
        deltas = []
        by_type = defaultdict(list)
        for query_id in sorted(query_types):
            candidate_score, baseline_score = scores[candidate][query_id], scores[baseline][query_id]
            difference = candidate_score - baseline_score
            deltas.append(difference)
            query_type = query_types[query_id]
            by_type[query_type].append(difference)
            delta_rows.append((name, query_id, query_type, candidate_score, baseline_score, difference))

        primary = bool(pair.get('primary'))
        factor = 1 if primary else len(definitions) - 1
        p, method, assignments = permutation_test(deltas, seed, permutations)
        adjusted = min(1.0, p * factor)
        lower, upper, p_t, p_wilcoxon = diagnostics(deltas, primary)
        rows.append((
            name, candidate, baseline, primary, len(deltas), *signs_count(deltas),
            mean(deltas), lower, upper, 0.95, method, assignments, p, factor,
            adjusted, p_t, p_wilcoxon, alpha, adjusted <= alpha,
        ))
        for query_type, values in sorted(by_type.items()):
            slice_rows.append((name, query_type, len(values), mean(values), *signs_count(values)))

    output = Path(output)
    write_tsv(output / 'comparisons.tsv', STATS_FIELDS, rows)
    write_tsv(output / 'comparison_per_query.tsv', DELTA_FIELDS, delta_rows)
    write_tsv(output / 'comparison_by_type.tsv', SLICE_FIELDS, slice_rows)
    return len(rows)
