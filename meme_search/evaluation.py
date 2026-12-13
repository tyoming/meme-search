import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .formats import QREL_FIELDS, save_qrels, write_tsv


PER_QUERY_FIELDS = (
    'system', 'query_id', 'query_type', 'split', 'ndcg_at_10', 'ap', 'rr',
    'retrieved', 'judged_top10', 'unjudged_top10', 'known_positive', 'known_relevant',
)
SUMMARY_FIELDS = (
    'system', 'split', 'queries', 'run_depth', 'ndcg_at_10', 'map', 'mrr',
    'queries_without_positive', 'queries_without_relevant', 'empty_rankings',
    'judged_top10', 'unjudged_top10',
)


def select_queries(queries, split):
    selected = {key: query for key, query in queries.items() if query.split == split}
    if not selected:
        raise ValueError(f'no queries in split {split!r}')
    return selected


def validate_references(runs, qrels, queries, documents):
    query_ids = set(queries)
    document_ids = set(documents)
    for (_, query_id), ranking in runs.items():
        if query_id not in query_ids:
            raise ValueError(f'run contains unknown query {query_id!r}')
        for row in ranking:
            if row.meme_id not in document_ids:
                raise ValueError(f'run contains unknown document {row.meme_id!r}')
    for query_id, meme_id in qrels:
        if query_id not in query_ids or meme_id not in document_ids:
            raise ValueError(f'qrels contains unknown query or document {(query_id, meme_id)}')


def top_pairs(runs, queries):
    return {
        (query_id, row.meme_id)
        for (_, query_id), ranking in runs.items() if query_id in queries
        for row in ranking[:10]
    }


def export_pool(path, runs, queries, judged, seed):
    pairs = sorted(top_pairs(runs, queries).difference(judged))
    random.Random(seed).shuffle(pairs)
    write_tsv(path, QREL_FIELDS, ((query_id, meme_id, '') for query_id, meme_id in pairs))
    return len(pairs)


def merge_grades(sources, path):
    merged = {}
    for source in sources:
        for key, grade in source.items():
            if grade is None:
                continue
            if key in merged and merged[key] != grade:
                raise ValueError(f'conflicting grades for {key}: {merged[key]} and {grade}')
            merged[key] = grade
    save_qrels(path, merged)
    return len(merged)


def dcg(grades):
    return sum((2**grade - 1) / math.log2(rank + 1) for rank, grade in enumerate(grades, 1))


def score_ranking(ranking, grades, depth):
    top10 = ranking[:10]
    judged = sum(row.meme_id in grades for row in top10)
    ideal = dcg(sorted(grades.values(), reverse=True)[:10])
    retrieved_gain = dcg(grades.get(row.meme_id, 0) for row in top10)
    known_relevant = sum(value == 2 for value in grades.values())
    precisions = []
    reciprocal_rank = 0.0
    for row in ranking[:depth]:
        if grades.get(row.meme_id) == 2:
            if not precisions:
                reciprocal_rank = 1 / row.rank
            precisions.append((len(precisions) + 1) / row.rank)
    return (
        retrieved_gain / ideal if ideal else 0.0,
        sum(precisions) / known_relevant if known_relevant else 0.0,
        reciprocal_rank,
        min(len(ranking), depth),
        judged,
        len(top10) - judged,
        sum(value > 0 for value in grades.values()),
        known_relevant,
    )


def evaluate(runs, grades, queries, systems, depth, output):
    if depth < 10:
        raise ValueError('run depth must be at least 10')
    if not systems or len(systems) != len(set(systems)):
        raise ValueError('provide a nonempty list of unique systems')
    available = {system for system, query_id in runs if query_id in queries}
    absent = sorted(set(systems) - available)
    if absent:
        raise ValueError(f'no rankings for selected queries: {", ".join(absent)}')
    by_query = defaultdict(dict)
    for (query_id, meme_id), grade in grades.items():
        by_query[query_id][meme_id] = grade

    relevant_runs = {key: ranking for key, ranking in runs.items() if key[0] in systems}
    missing = sorted(top_pairs(relevant_runs, queries).difference(grades))
    if missing:
        first = ', '.join(f'{query_id}/{meme_id}' for query_id, meme_id in missing[:5])
        raise ValueError(f'{len(missing)} top-10 pairs are missing qrels ({first})')

    rows = []
    summary = []
    for system in systems:
        scores = []
        for query_id, query in queries.items():
            ranking = runs.get((system, query_id), ())
            result = score_ranking(ranking, by_query[query_id], depth)
            scores.append(result)
            rows.append((system, query_id, query.query_type, query.split, *result))
        ndcg, ap, rr, retrieved, judged, unjudged, positive, relevant = zip(*scores)
        summary.append((
            system, next(iter(queries.values())).split, len(scores), depth,
            mean(ndcg), mean(ap), mean(rr), positive.count(0), relevant.count(0),
            retrieved.count(0), sum(judged), sum(unjudged),
        ))

    output = Path(output)
    write_tsv(output / 'metrics_per_query.tsv', PER_QUERY_FIELDS, rows)
    write_tsv(output / 'metrics_summary.tsv', SUMMARY_FIELDS, summary)
    return [dict(zip(SUMMARY_FIELDS, row)) for row in summary]
