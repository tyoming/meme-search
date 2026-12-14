import csv
import hashlib
import json
import os
import random
import statistics
import time
import tomllib
from collections import defaultdict
from pathlib import Path

import numpy as np

from .bm25 import Match
from .cache import collect_manifest, sha256_file, write_json, write_text_atomic
from .clip_encoder import (
    CLIPOnnxEncoder, build_or_load_clip_embeddings, find_extreme_aspect_examples,
)
from .corpus import prepare_corpus
from .dense import (
    DenseExactIndex, MiniLMEncoder, build_or_load_minilm_embeddings, embedding_diagnostics,
)
from .engine import ALL_MODES, CLIP_RUN_MODES, MAIN_RUN_MODES, SearchEngine
from .evaluation import evaluate, export_pool, select_queries, validate_references
from .formats import (
    QREL_FIELDS, RUN_FIELDS, load_corpus, load_qrels, load_queries, load_runs, write_tsv,
)
from .ivf import IVFIndex, build_or_load_ivf, find_boundary_miss
from .significance import compare as run_comparisons


def read_toml(path: str | Path) -> dict:
    with Path(path).open('rb') as handle:
        return tomllib.load(handle)


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.array(values, dtype=np.float64), p))


def _ensure_corpus_manifest(config: dict) -> Path:
    corpus_cfg = config['corpus']
    manifest = Path(corpus_cfg.get('manifest', 'artifacts/cp2/corpus/corpus.jsonl'))
    if not manifest.is_file():
        prepare_corpus(
            corpus_cfg['archive'],
            manifest.parent,
            corpus_cfg['md5'],
            corpus_cfg['minimum'],
            corpus_cfg.get('sample_size'),
        )
    return manifest


def build_all_indexes(config_path: str | Path, force: bool = False) -> dict:
    """Build or load corpus, MiniLM embeddings, 64-cluster IVF, and CLIP A/B embeddings."""
    config = read_toml(config_path)
    manifest_path = _ensure_corpus_manifest(config)
    documents = load_corpus(manifest_path)

    dense_cfg = config['dense']
    minilm_encoder = MiniLMEncoder(
        model_id=dense_cfg['model_id'],
        revision=dense_cfg['revision'],
        threads=int(dense_cfg.get('threads', 8)),
        batch_size=int(dense_cfg.get('batch_size', 64)),
    )
    vectors, meme_ids, minilm_meta = build_or_load_minilm_embeddings(
        documents, manifest_path, dense_cfg['output'], encoder=minilm_encoder, force=force, check_thumbnails=True,
    )

    ivf_cfg = config['ivf']
    ivf_index, ivf_meta = build_or_load_ivf(
        vectors, meme_ids, minilm_meta, ivf_cfg['output'],
        n_clusters=int(ivf_cfg['n_clusters']),
        seed=int(ivf_cfg['seed']),
        n_init=int(ivf_cfg.get('n_init', 10)),
        force=force,
    )

    clip_cfg = config['clip']
    clip_encoder = CLIPOnnxEncoder(
        model_dir=clip_cfg['model_dir'],
        repo_id=clip_cfg['repo_id'],
        revision=clip_cfg['revision'],
        vision_file=clip_cfg['vision_file'],
        text_file=clip_cfg['text_file'],
        threads=int(clip_cfg.get('threads', 8)),
        batch_size=int(clip_cfg.get('batch_size', 16)),
    )
    clip_a_vecs, _, clip_a_meta = build_or_load_clip_embeddings(
        documents, manifest_path, 'A', clip_cfg['output_a'], encoder=clip_encoder, force=force,
    )
    clip_b_vecs, _, clip_b_meta = build_or_load_clip_embeddings(
        documents, manifest_path, 'B', clip_cfg['output_b'], encoder=clip_encoder, force=force,
    )

    queries = load_queries(config['evaluation']['queries'])
    dev_queries = select_queries(queries, 'dev')
    sample_q_texts = [q.query for q in list(dev_queries.values())[:4]]
    clip_inspection = clip_encoder.inspect_models(sample_queries=sample_q_texts)

    # Embedding space diagnostics (cosine distribution & hubness across all 32 queries)
    minilm_q_vecs = {qid: minilm_encoder.encode_query(q.query) for qid, q in queries.items()}
    clip_q_vecs = {qid: clip_encoder.encode_query(q.query) for qid, q in queries.items()}
    diag = {
        'minilm': embedding_diagnostics(vectors, meme_ids, minilm_q_vecs, top_k=10),
        'clip_a': embedding_diagnostics(clip_a_vecs, meme_ids, clip_q_vecs, top_k=10),
        'clip_b': embedding_diagnostics(clip_b_vecs, meme_ids, clip_q_vecs, top_k=10),
        'aspect_ratios': find_extreme_aspect_examples(documents, manifest_path, top_n=5),
    }

    summary = {
        'manifest': collect_manifest('build-indexes', config_path, seed=int(config['evaluation']['seed'])),
        'corpus_manifest': str(manifest_path),
        'corpus_sha256': sha256_file(manifest_path),
        'documents': len(documents),
        'minilm': minilm_meta,
        'ivf': ivf_meta,
        'clip_inspection': clip_inspection,
        'clip_a': clip_a_meta,
        'clip_b': clip_b_meta,
        'diagnostics': diag,
    }
    out_dir = Path(ivf_cfg['output']).parent
    write_json(out_dir / 'build_manifest.json', summary)
    return summary


def benchmark_ivf(
    config_path: str | Path,
    output_dir: str | Path,
    nprobes: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64),
    passes: int = 12,
    warmups: int = 2,
    seed: int = 20260605,
) -> dict:
    """Measure IVF vs Exact (ANN Recall@10/50, comparisons, memory, RRF stability, latency)."""
    config = read_toml(config_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = SearchEngine.from_config(config_path)
    exact_index = engine._ensure_minilm_index()
    ivf_index = engine._ensure_ivf_index()
    bm25 = engine._get_bm25()
    encoder = engine._get_minilm_encoder()
    queries = load_queries(config['evaluation']['queries'])
    rrf_k = int(config['fusion'].get('rrf_k', 60))
    branch_depth = int(config['fusion'].get('branch_depth', 50))

    # Pre-encode query vectors so vector-search benchmark isolates index traversal from encoder time.
    q_vecs = {qid: encoder.encode_query(q.query) for qid, q in queries.items()}

    # 1. Exact parity assertion at nprobe == n_clusters across ALL queries (dev + test).
    for qid, q_vec in q_vecs.items():
        exact50 = exact_index.search_vector(q_vec, limit=50)
        ivf50, _ = ivf_index.search_vector(q_vec, limit=50, nprobe=ivf_index.n_clusters)
        if [h.meme_id for h in exact50[:10]] != [h.meme_id for h in ivf50[:10]]:
            raise AssertionError(f'IVF nprobe={ivf_index.n_clusters} top-10 mismatch with exact on {qid}')
        if [h.meme_id for h in exact50] != [h.meme_id for h in ivf50]:
            raise AssertionError(f'IVF nprobe={ivf_index.n_clusters} top-50 mismatch with exact on {qid}')

    def measure_split(split_name: str):
        split_queries = select_queries(queries, split_name)
        qids = list(split_queries.keys())
        exact_top10 = {qid: [h.meme_id for h in exact_index.search_vector(q_vecs[qid], limit=10)] for qid in qids}
        exact_top50 = {qid: [h.meme_id for h in exact_index.search_vector(q_vecs[qid], limit=50)] for qid in qids}
        bm25_lists = {qid: bm25.search(split_queries[qid].query, limit=branch_depth) for qid in qids}
        exact_lists = {qid: exact_index.search_vector(q_vecs[qid], limit=branch_depth) for qid in qids}

        from .fusion import rrf_fuse
        exact_rrf = {qid: [h.meme_id for h in rrf_fuse([bm25_lists[qid], exact_lists[qid]], k=rrf_k, limit=50)] for qid in qids}

        # Latency schedule across ('exact', nprobe_1, ...) in shuffled order per pass.
        modes = ['exact'] + [f'nprobe_{np_val}' for np_val in nprobes]
        timings: dict[str, list[float]] = {m: [] for m in modes}
        rng = random.Random(seed)

        for pass_idx in range(warmups + passes):
            pairs = [(m, qid) for m in modes for qid in qids]
            rng.shuffle(pairs)
            for mode_name, qid in pairs:
                qv = q_vecs[qid]
                t0 = time.perf_counter()
                if mode_name == 'exact':
                    exact_index.search_vector(qv, limit=50)
                else:
                    np_val = int(mode_name.split('_')[1])
                    ivf_index.search_vector(qv, limit=50, nprobe=np_val)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if pass_idx >= warmups:
                    timings[mode_name].append(dt_ms)

        rows = []
        exact_row = {
            'split': split_name,
            'method': 'exact',
            'nprobe': ivf_index.n_clusters,
            'queries': len(qids),
            'n_obs': len(timings['exact']),
            'ann_recall_at_10': 1.0,
            'ann_recall_at_50': 1.0,
            'centroid_comparisons': 0,
            'doc_comparisons': ivf_index.count,
            'total_comparisons': ivf_index.count,
            'candidate_fraction': 1.0,
            'rrf_overlap_at_10': 1.0,
            'rrf_overlap_at_20': 1.0,
            'rrf_overlap_at_50': 1.0,
            'p50_ms': round(_percentile(timings['exact'], 50), 4),
            'p95_ms': round(_percentile(timings['exact'], 95), 4),
        }
        rows.append(exact_row)

        for np_val in nprobes:
            r10, r50, c_cmp, d_cmp, frac, ov10, ov20, ov50 = [], [], [], [], [], [], [], []
            for qid in qids:
                ivf_hits, stats = ivf_index.search_vector(q_vecs[qid], limit=50, nprobe=np_val)
                ivf_ids = [h.meme_id for h in ivf_hits]
                r10.append(len(set(ivf_ids[:10]) & set(exact_top10[qid])) / 10.0)
                r50.append(len(set(ivf_ids[:50]) & set(exact_top50[qid])) / 50.0)
                c_cmp.append(stats['centroid_comparisons'])
                d_cmp.append(stats['doc_comparisons'])
                frac.append(stats['candidate_fraction'])

                ivf_rrf = [h.meme_id for h in rrf_fuse([bm25_lists[qid], ivf_hits], k=rrf_k, limit=50)]
                ov10.append(len(set(ivf_rrf[:10]) & set(exact_rrf[qid][:10])) / 10.0)
                ov20.append(len(set(ivf_rrf[:20]) & set(exact_rrf[qid][:20])) / 20.0)
                ov50.append(len(set(ivf_rrf[:50]) & set(exact_rrf[qid][:50])) / 50.0)

            key = f'nprobe_{np_val}'
            rows.append({
                'split': split_name,
                'method': f'ivf_nprobe_{np_val}',
                'nprobe': np_val,
                'queries': len(qids),
                'n_obs': len(timings[key]),
                'ann_recall_at_10': round(statistics.mean(r10), 6),
                'ann_recall_at_50': round(statistics.mean(r50), 6),
                'centroid_comparisons': round(statistics.mean(c_cmp), 2),
                'doc_comparisons': round(statistics.mean(d_cmp), 2),
                'total_comparisons': round(statistics.mean(c_cmp) + statistics.mean(d_cmp), 2),
                'candidate_fraction': round(statistics.mean(frac), 6),
                'rrf_overlap_at_10': round(statistics.mean(ov10), 6),
                'rrf_overlap_at_20': round(statistics.mean(ov20), 6),
                'rrf_overlap_at_50': round(statistics.mean(ov50), 6),
                'p50_ms': round(_percentile(timings[key], 50), 4),
                'p95_ms': round(_percentile(timings[key], 95), 4),
            })
        return rows

    dev_rows = measure_split('dev')
    test_rows = measure_split('test')

    # Select working nprobe strictly on dev: ANN Recall@10 >= 0.90, min p50_ms (tie-break: min doc_comparisons, min nprobe).
    ivf_dev_only = [row for row in dev_rows if row['method'] != 'exact']
    eligible = [row for row in ivf_dev_only if row['ann_recall_at_10'] >= 0.90]
    pool = eligible or ivf_dev_only
    chosen = min(pool, key=lambda r: (r['p50_ms'], r['doc_comparisons'], r['nprobe']))
    chosen_nprobe = int(chosen['nprobe'])

    # Find boundary-miss examples at chosen_nprobe and at nprobe=4 for pedagogical inspection.
    boundary_examples = []
    for np_check in sorted({chosen_nprobe, 4}):
        for qid in select_queries(queries, 'dev'):
            miss = find_boundary_miss(exact_index, ivf_index, q_vecs[qid], qid, nprobe=np_check, k=10)
            if miss is not None:
                boundary_examples.append(miss)
                break

    fields = tuple(dev_rows[0].keys())
    write_tsv(out_dir / 'ivf_dev.tsv', fields, ([row[k] for k in fields] for row in dev_rows))
    write_tsv(out_dir / 'ivf_test.tsv', fields, ([row[k] for k in fields] for row in test_rows))

    summary = {
        'manifest': collect_manifest('ivf-bench', config_path, seed=seed, passes=passes, warmups=warmups),
        'exact_parity_verified_at_nprobe': ivf_index.n_clusters,
        'memory_bytes': ivf_index.memory_bytes(),
        'cluster_sizes': ivf_index.cluster_size_stats(),
        'build_seconds': round(ivf_index.build_seconds, 4),
        'selection_rule': 'dev ANN Recall@10 >= 0.90, minimize p50_ms (tie-break: doc_comparisons, nprobe)',
        'chosen_nprobe': chosen_nprobe,
        'chosen_dev_row': chosen,
        'boundary_examples': boundary_examples,
        'dev': dev_rows,
        'test': test_rows,
    }
    write_json(out_dir / 'ivf_summary.json', summary)
    return summary


def benchmark_latency(
    config_path: str | Path,
    output_dir: str | Path,
    passes: int = 12,
    warmups: int = 2,
    seed: int = 20260605,
) -> dict:
    """Measure cold-start and warmed online p50/p95 CPU latencies per stage across dev queries."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = read_toml(config_path)
    queries = list(select_queries(load_queries(config['evaluation']['queries']), 'dev').values())
    sample_query = queries[0].query

    # 1. Cold start: fresh engine instance per cold probe (without preloading models).
    cold_modes = ('bm25', 'dense_exact', 'hybrid_rrf', 'final', 'clip_image', 'clip_candidates', 'clip_rerank', 'clip_both')
    cold_start_ms = {}
    for mode in cold_modes:
        cold_engine = SearchEngine.from_config(config_path)
        t0 = time.perf_counter()
        cold_engine.search_with_trace(sample_query, mode=mode, limit=10, use_ce_cache=False)
        cold_start_ms[mode] = round((time.perf_counter() - t0) * 1000.0, 2)

    # 2. Warmed steady-state latency with CE cache OFF and shuffled (mode, query) passes.
    engine = SearchEngine.from_config(config_path)
    specs = [
        ('bm25', 'bm25', {}),
        ('dense_exact', 'dense_exact', {}),
        ('dense_ivf', 'dense_ivf', {}),
        ('hybrid_rrf', 'hybrid_rrf', {}),
        ('final', 'final', {'rerank_depth': 20}),
        ('final_depth10', 'final', {'rerank_depth': 10}),
        ('final_depth50', 'final', {'rerank_depth': 50}),
        ('final_weighted', 'final_weighted', {'rerank_depth': 20}),
        ('clip_image', 'clip_image', {}),
        ('clip_candidates', 'clip_candidates', {'rerank_depth': 20}),
        ('clip_rerank', 'clip_rerank', {'rerank_depth': 20}),
        ('clip_both', 'clip_both', {'rerank_depth': 20}),
    ]
    engine.preload([m for _, m, _ in specs])

    records: dict[str, list[dict[str, float]]] = {label: [] for label, _, _ in specs}
    rng = random.Random(seed)
    for pass_idx in range(warmups + passes):
        schedule = [(label, mode, kw, q) for label, mode, kw in specs for q in queries]
        rng.shuffle(schedule)
        for label, mode, kw, q in schedule:
            res = engine.search_with_trace(q.query, mode=mode, limit=10, use_ce_cache=False, query_id=q.query_id, **kw)
            if pass_idx >= warmups:
                records[label].append(res.timings_ms)

    stage_keys = (
        'bm25_ms', 'minilm_encode_ms', 'dense_exact_ms', 'dense_ivf_ms',
        'clip_encode_ms', 'clip_search_ms', 'fusion_ms', 'rerank_ms', 'visual_rerank_ms', 'total_ms',
    )
    rows = []
    for label, mode, kw in specs:
        obs = records[label]
        row = {
            'system': label,
            'mode': mode,
            'n_obs': len(obs),
            'rerank_depth': kw.get('rerank_depth', ''),
        }
        for key in stage_keys:
            vals = [item[key] for item in obs if key in item]
            row[f'{key}_p50'] = round(_percentile(vals, 50), 3) if vals else ''
            row[f'{key}_p95'] = round(_percentile(vals, 95), 3) if vals else ''
        rows.append(row)

    fields = tuple(rows[0].keys())
    write_tsv(out_dir / 'latency.tsv', fields, ([row[k] for k in fields] for row in rows))
    payload = {
        'manifest': collect_manifest('latency-bench', config_path, seed=seed, passes=passes, warmups=warmups, queries=len(queries)),
        'cold_start_ms': cold_start_ms,
        'rows': rows,
    }
    write_json(out_dir / 'latency.json', payload)
    return payload


def _provenance_record(query_id: str, traces: dict[str, dict]) -> dict:
    """Summarize candidate provenance between textual branches, CLIP branches, and rerankers."""
    bm25_ids = [h['meme_id'] for h in traces.get('bm25', {}).get('stages', {}).get('bm25', [])]
    ivf_ids = [h['meme_id'] for h in traces.get('final', {}).get('stages', {}).get('dense_ivf', [])]
    text_union50 = set(bm25_ids) | set(ivf_ids)

    clip_top50 = [h['meme_id'] for h in traces.get('clip_image', {}).get('matches', [])]
    clip_new_in_50 = [m for m in clip_top50 if m not in text_union50]

    cand_res = traces.get('clip_candidates', {})
    cand_top20 = [h['meme_id'] for h in cand_res.get('stages', {}).get('fused', [])[:20]]
    cand_top10 = [h['meme_id'] for h in cand_res.get('matches', [])[:10]]
    new_from_clip_in_top20 = [m for m in cand_top20 if m not in text_union50]
    new_from_clip_in_top10 = [m for m in cand_top10 if m not in text_union50]

    final_top10 = [h['meme_id'] for h in traces.get('final', {}).get('matches', [])[:10]]
    rerank_top10 = [h['meme_id'] for h in traces.get('clip_rerank', {}).get('matches', [])[:10]]
    both_top10 = [h['meme_id'] for h in traces.get('clip_both', {}).get('matches', [])[:10]]

    # Textual docs present in text_union50 that rose into top-10 via clip_candidates or clip_rerank
    final_rank_map = {m: r for r, m in enumerate(final_top10, 1)}
    rerank_boosted = [
        m for r, m in enumerate(rerank_top10, 1)
        if m in text_union50 and (m not in final_rank_map or r < final_rank_map[m])
    ]
    cand_boosted_from_text = [
        m for r, m in enumerate(cand_top10, 1)
        if m in text_union50 and (m not in final_rank_map or r < final_rank_map[m])
    ]

    ce_diag = traces.get('final', {}).get('diagnostics', {}).get('rerank', {})
    return {
        'query_id': query_id,
        'clip_top50_outside_text_union50': len(clip_new_in_50),
        'new_from_clip_in_clip_candidates_top20': new_from_clip_in_top20,
        'new_from_clip_in_clip_candidates_top10': new_from_clip_in_top10,
        'new_from_clip_in_clip_both_top10': [m for m in both_top10 if m not in text_union50],
        'text_docs_boosted_in_clip_candidates_top10': cand_boosted_from_text,
        'text_docs_boosted_in_clip_rerank_top10': rerank_boosted,
        'final_vs_clip_rerank_top10_overlap': len(set(final_top10) & set(rerank_top10)),
        'final_vs_clip_candidates_top10_overlap': len(set(final_top10) & set(cand_top10)),
        'ce_ties_in_final_top20': ce_diag.get('ties_in_prefix', 0),
        'ce_tie_crosses_top10': ce_diag.get('tie_crosses_top10', False),
        'ce_top10_changed_count': ce_diag.get('top10_changed_count', 0),
    }


def _serialize_matches(matches: list[Match]) -> list[dict]:
    return [{'meme_id': m.meme_id, 'rank': m.rank, 'score': m.score} for m in matches]


def _run_systems_batch(
    engine: SearchEngine,
    queries: dict,
    specs: list[tuple[str, str, dict]],
    run_depth: int,
    seed: int,
) -> tuple[list[tuple], dict[str, dict[str, dict]], dict]:
    """Execute `specs` across `queries`, returning run rows, trace dict, and empty-ranking summary."""
    run_rows = []
    traces: dict[str, dict[str, dict]] = defaultdict(dict)
    empty_counts: dict[str, int] = {label: 0 for label, _, _ in specs}

    for label, mode, overrides in specs:
        for qid, query in queries.items():
            res = engine.search_with_trace(
                query.query,
                mode=mode,
                limit=run_depth,
                query_id=qid,
                seed=seed,
                **overrides,
            )
            if not res.matches:
                empty_counts[label] += 1
            for hit in res.matches:
                run_rows.append((label, qid, hit.meme_id, hit.rank, hit.score))
            traces[qid][label] = {
                'matches': _serialize_matches(res.matches),
                'stages': {name: _serialize_matches(items) for name, items in res.stages.items()},
                'diagnostics': {k: v for k, v in res.diagnostics.items() if k != 'prefix_scores'},
                'timings_ms': res.timings_ms,
            }
    engine.flush_caches()
    return run_rows, traces, empty_counts


def run_dev_suite(config_path: str | Path, output_dir: str | Path | None = None) -> dict:
    """Run all dev alternatives (tuning grid, IVF, CE depths, CLIP A/B, negative control) and export pool_dev.tsv."""
    config = read_toml(config_path)
    eval_cfg = config['evaluation']
    seed = int(eval_cfg['seed'])
    run_depth = int(eval_cfg['run_depth'])
    out_dir = Path(output_dir or 'artifacts/dev')
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = SearchEngine.from_config(config_path)
    queries = select_queries(load_queries(eval_cfg['queries']), 'dev')

    specs = [
        ('bm25', 'bm25', {}),
        ('dense_exact', 'dense_exact', {}),
        ('dense_ivf', 'dense_ivf', {}),
        ('hybrid_rrf', 'hybrid_rrf', {}),
        ('hybrid_rrf_exact', 'hybrid_rrf_exact', {}),
        ('final', 'final', {'rerank_depth': 20}),
        ('final_depth10', 'final', {'rerank_depth': 10}),
        ('final_depth50', 'final', {'rerank_depth': 50}),
        ('final_weighted_025', 'final_weighted', {'bm25_weight': 0.25, 'rerank_depth': 20}),
        ('final_weighted_050', 'final_weighted', {'bm25_weight': 0.50, 'rerank_depth': 20}),
        ('final_weighted_075', 'final_weighted', {'bm25_weight': 0.75, 'rerank_depth': 20}),
        ('clip_image_a', 'clip_image', {'clip_variant': 'A'}),
        ('clip_image_b', 'clip_image', {'clip_variant': 'B'}),
        ('clip_candidates', 'clip_candidates', {}),
        ('clip_rerank', 'clip_rerank', {}),
        ('clip_both', 'clip_both', {}),
        ('clip_rerank_shuffled', 'clip_rerank_shuffled', {}),
    ]
    run_rows, traces, empty_counts = _run_systems_batch(engine, queries, specs, run_depth, seed)
    run_path = out_dir / 'runs_dev.tsv'
    write_tsv(run_path, RUN_FIELDS, run_rows)
    write_text_atomic(
        out_dir / 'stage_traces_dev.jsonl',
        '\n'.join(json.dumps({'query_id': qid, **traces[qid]}, ensure_ascii=False) for qid in queries) + '\n',
    )

    runs = load_runs([run_path])
    pool_count = export_pool(out_dir / 'pool_dev.tsv', runs, queries, {}, seed)

    # Diagnostics: CLIP A vs B overlap, negative control overlap, CE depth overlaps, provenance.
    a_vs_b_overlaps = []
    shuf_overlaps = []
    provenance = []
    for qid in queries:
        top_a = [h['meme_id'] for h in traces[qid]['clip_image_a']['matches'][:10]]
        top_b = [h['meme_id'] for h in traces[qid]['clip_image_b']['matches'][:10]]
        a_vs_b_overlaps.append(len(set(top_a) & set(top_b)) / 10.0)
        top_rerank = [h['meme_id'] for h in traces[qid]['clip_rerank']['matches'][:10]]
        top_shuf = [h['meme_id'] for h in traces[qid]['clip_rerank_shuffled']['matches'][:10]]
        top_final = [h['meme_id'] for h in traces[qid]['final']['matches'][:10]]
        shuf_overlaps.append({
            'query_id': qid,
            'clip_rerank_vs_final_top10_exact_pos': sum(a == b for a, b in zip(top_rerank, top_final)),
            'shuffled_vs_final_top10_exact_pos': sum(a == b for a, b in zip(top_shuf, top_final)),
            'shuffled_vs_clip_rerank_top10_exact_pos': sum(a == b for a, b in zip(top_shuf, top_rerank)),
        })
        provenance.append(_provenance_record(qid, traces[qid]))

    diag = {
        'manifest': collect_manifest('run-dev', config_path, seed=seed, split='dev'),
        'systems': [label for label, _, _ in specs],
        'queries': len(queries),
        'pool_dev_pairs': pool_count,
        'empty_rankings': empty_counts,
        'clip_a_vs_b_mean_top10_overlap': round(statistics.mean(a_vs_b_overlaps), 4),
        'negative_control': shuf_overlaps,
        'provenance': provenance,
    }
    write_json(out_dir / 'dev_diagnostics.json', diag)
    return diag


def _export_stratified_recheck(
    blind_pairs: list[tuple[str, str]],
    queries: dict,
    output_path: Path,
    fraction: float = 0.10,
    seed: int = 20260605,
) -> int:
    by_type: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for pair in sorted(blind_pairs):
        by_type[queries[pair[0]].query_type].append(pair)
    rng = random.Random(seed)
    chosen = []
    for query_type in sorted(by_type):
        group = by_type[query_type]
        k = max(1, round(len(group) * fraction))
        chosen.extend(rng.sample(group, min(k, len(group))))
    rng.shuffle(chosen)
    write_tsv(output_path, QREL_FIELDS, ((qid, mid, '') for qid, mid in chosen))
    return len(chosen)


def run_test_suite(config_path: str | Path, output_dir: str | Path | None = None) -> dict:
    """Run all 9 test systems (BM25 + 8 new), export traces, provenance, and team pooling sheets."""
    config = read_toml(config_path)
    eval_cfg = config['evaluation']
    seed = int(eval_cfg['seed'])
    run_depth = int(eval_cfg['run_depth'])
    out_dir = Path(output_dir or eval_cfg['output'])
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = SearchEngine.from_config(config_path)
    all_queries = load_queries(eval_cfg['queries'])
    test_queries = select_queries(all_queries, 'test')
    cp2_qrels = load_qrels(eval_cfg['cp2_qrels'])

    specs = [(mode, mode, {}) for mode in (*MAIN_RUN_MODES, *CLIP_RUN_MODES)]
    run_rows, traces, empty_counts = _run_systems_batch(engine, test_queries, specs, run_depth, seed)

    runs_path = out_dir / 'runs.tsv'
    new_only_path = out_dir / 'runs_new_only.tsv'
    write_tsv(runs_path, RUN_FIELDS, run_rows)
    write_tsv(new_only_path, RUN_FIELDS, (row for row in run_rows if row[0] != 'bm25'))
    write_text_atomic(
        out_dir / 'stage_traces.jsonl',
        '\n'.join(json.dumps({'query_id': qid, **traces[qid]}, ensure_ascii=False) for qid in test_queries) + '\n',
    )

    runs = load_runs([runs_path])
    new_pairs = export_pool(out_dir / 'pool_test_new.tsv', runs, test_queries, cp2_qrels, seed)
    blind_all_pairs = export_pool(out_dir / 'pool_test_blind_all.tsv', runs, test_queries, {}, seed)
    blind_list = list(load_qrels(out_dir / 'pool_test_blind_all.tsv', allow_blank=True))
    recheck_count = _export_stratified_recheck(
        blind_list, test_queries, out_dir / 'pool_test_recheck_10pct.tsv', fraction=0.10, seed=seed,
    )

    provenance = [_provenance_record(qid, traces[qid]) for qid in test_queries]

    # Visual diagnostic queries (if configured)
    diag_summary = None
    vdiag_path = eval_cfg.get('visual_diag_queries')
    if vdiag_path and Path(vdiag_path).is_file():
        vdiag_queries = load_queries(vdiag_path)
        vdiag_dir = out_dir.parent / 'visual_diag'
        vdiag_dir.mkdir(parents=True, exist_ok=True)
        v_rows, v_traces, v_empty = _run_systems_batch(engine, vdiag_queries, specs, run_depth, seed)
        v_run_path = vdiag_dir / 'runs_visual_diag.tsv'
        write_tsv(v_run_path, RUN_FIELDS, v_rows)
        write_text_atomic(
            vdiag_dir / 'stage_traces_visual_diag.jsonl',
            '\n'.join(json.dumps({'query_id': qid, **v_traces[qid]}, ensure_ascii=False) for qid in vdiag_queries) + '\n',
        )
        v_runs = load_runs([v_run_path])
        v_pool_count = export_pool(vdiag_dir / 'pool_visual_diag.tsv', v_runs, vdiag_queries, {}, seed)
        v_prov = [_provenance_record(qid, v_traces[qid]) for qid in vdiag_queries]
        diag_summary = {
            'queries': len(vdiag_queries),
            'pool_pairs': v_pool_count,
            'empty_rankings': v_empty,
            'total_clip_new_in_top10': sum(len(p['new_from_clip_in_clip_candidates_top10']) for p in v_prov),
            'total_clip_new_in_top20': sum(len(p['new_from_clip_in_clip_candidates_top20']) for p in v_prov),
            'provenance': v_prov,
        }
        write_json(vdiag_dir / 'provenance_visual_diag.json', diag_summary)

    summary = {
        'manifest': collect_manifest('run-test', config_path, seed=seed, split='test'),
        'systems': [label for label, _, _ in specs],
        'queries': len(test_queries),
        'run_depth': run_depth,
        'empty_rankings': empty_counts,
        'cp2_existing_qrels': len(cp2_qrels),
        'pool_test_new_pairs': new_pairs,
        'pool_test_blind_all_pairs': blind_all_pairs,
        'pool_test_recheck_10pct_pairs': recheck_count,
        'total_clip_new_in_top10': sum(len(p['new_from_clip_in_clip_candidates_top10']) for p in provenance),
        'total_clip_new_in_top20': sum(len(p['new_from_clip_in_clip_candidates_top20']) for p in provenance),
        'provenance': provenance,
        'visual_diag': diag_summary,
    }
    write_json(out_dir / 'test_summary.json', summary)
    return summary


def select_dev_params(
    runs_path: str | Path,
    queries_path: str | Path,
    qrels_path: str | Path,
    output_dir: str | Path,
    split: str = 'dev',
) -> dict:
    """Evaluate dev runs on manual dev qrels and select weighted alpha, CE depth, CLIP variant, and CLIP mode."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    queries = select_queries(load_queries(queries_path), split)
    runs = load_runs([runs_path])
    grades = load_qrels(qrels_path)
    systems = sorted({system for system, qid in runs if qid in queries})
    summary = evaluate(runs, grades, queries, systems, depth=50, output=out_dir)
    by_sys = {row['system']: row for row in summary}

    # 1. Weighted fusion alpha in {0.25, 0.50, 0.75}, tie-break: 0.50 then smaller BM25 weight
    weight_candidates = [
        (0.25, 'final_weighted_025'),
        (0.50, 'final_weighted_050'),
        (0.75, 'final_weighted_075'),
    ]
    available_weights = [(w, name) for w, name in weight_candidates if name in by_sys]
    best_weight = max(
        available_weights,
        key=lambda item: (by_sys[item[1]]['ndcg_at_10'], item[0] == 0.50, -item[0]),
    )[0] if available_weights else None

    # 2. CLIP preprocessing variant A vs B (tie-break: A)
    best_clip_variant = None
    if 'clip_image_a' in by_sys and 'clip_image_b' in by_sys:
        best_clip_variant = 'B' if by_sys['clip_image_b']['ndcg_at_10'] > by_sys['clip_image_a']['ndcg_at_10'] else 'A'

    # 3. CLIP integration mode vs final (must achieve positive delta over final)
    best_clip_mode = None
    if 'final' in by_sys:
        final_ndcg = by_sys['final']['ndcg_at_10']
        clip_candidates = [m for m in ('clip_rerank', 'clip_candidates', 'clip_both') if m in by_sys]
        better = [m for m in clip_candidates if by_sys[m]['ndcg_at_10'] > final_ndcg]
        if better:
            # Simpler order preference on tie: clip_rerank < clip_candidates < clip_both
            simplicity = {'clip_rerank': 0, 'clip_candidates': 1, 'clip_both': 2}
            best_clip_mode = max(better, key=lambda m: (by_sys[m]['ndcg_at_10'], -simplicity[m]))

    selection = {
        'chosen_bm25_weight': best_weight,
        'chosen_clip_variant': best_clip_variant,
        'chosen_clip_mode_for_demo': best_clip_mode or 'final_text_only',
        'summary': summary,
    }
    write_json(out_dir / 'dev_selection.json', selection)
    return selection


def _diagnose_query_failure(
    qid: str,
    query_text: str,
    query_type: str,
    system_name: str,
    top_hit: str | None,
    qrels_for_query: dict[str, int],
    traces_for_query: dict,
    ndcg_at_10: float | None = None,
) -> dict:
    sys_trace = traces_for_query.get(system_name, {})
    stages = sys_trace.get('stages', {})
    bm25_ranks = {h['meme_id']: h['rank'] for h in traces_for_query.get('bm25', {}).get('matches', [])}
    exact_ranks = {h['meme_id']: h['rank'] for h in traces_for_query.get('dense_exact', {}).get('matches', [])}
    ivf_ranks = {h['meme_id']: h['rank'] for h in stages.get('dense_ivf', [])}
    clip_ranks = {h['meme_id']: h['rank'] for h in traces_for_query.get('clip_image', {}).get('matches', [])}
    fused_ranks = {h['meme_id']: h['rank'] for h in stages.get('fused', [])}
    final_ranks = {h['meme_id']: h['rank'] for h in sys_trace.get('matches', [])}

    positives = [(mid, grade) for mid, grade in qrels_for_query.items() if grade >= 1]
    if not positives:
        return {
            'query_id': qid,
            'query': query_text,
            'query_type': query_type,
            'system': system_name,
            'ndcg_at_10': round(ndcg_at_10, 6) if ndcg_at_10 is not None else None,
            'top_meme_id': top_hit,
            'top_meme_grade': qrels_for_query.get(top_hit, 0) if top_hit else None,
            'best_known_relevant_id': None,
            'best_known_grade': 0,
            'first_lost_stage': 'no_relevant_in_pool',
            'details': 'No graded relevant meme (grade >= 1) in current pool; ambiguous between corpus coverage, retrieval miss, and unjudged tail.',
        }

    def _diag_sort_key(item: tuple[str, int]) -> tuple:
        mid, grade = item
        sys_rank = final_ranks.get(mid)
        outside_top10 = sys_rank is None or sys_rank > 10
        not_rank1 = sys_rank != 1
        # Prefer highest grade among positives that missed top-10 (or at least missed rank 1)
        return (
            1 if not_rank1 else 0,
            grade,
            1 if outside_top10 else 0,
            sys_rank if sys_rank is not None else 10**6,
            mid,
        )

    best_rel_id, best_rel_grade = max(positives, key=_diag_sort_key)

    if best_rel_id not in bm25_ranks and best_rel_id not in ivf_ranks and best_rel_id not in clip_ranks:
        stage = 'ivf_missed_exact_had' if best_rel_id in exact_ranks else 'missed_in_all_branches_top50'
    elif best_rel_id not in fused_ranks or fused_ranks[best_rel_id] > 20:
        stage = 'outside_rerank_prefix_top20'
    elif best_rel_id not in final_ranks or final_ranks[best_rel_id] > 10:
        stage = 'demoted_below_top10_at_rerank'
    elif final_ranks.get(best_rel_id) == 1:
        stage = 'top1_relevant_incomplete_top10_recall'
    else:
        stage = 'ranked_below_higher_error_in_top10'

    return {
        'query_id': qid,
        'query': query_text,
        'query_type': query_type,
        'system': system_name,
        'ndcg_at_10': round(ndcg_at_10, 6) if ndcg_at_10 is not None else None,
        'top_meme_id': top_hit,
        'top_meme_grade': qrels_for_query.get(top_hit, 0) if top_hit else None,
        'best_known_relevant_id': best_rel_id,
        'best_known_grade': best_rel_grade,
        'ranks': {
            'bm25': bm25_ranks.get(best_rel_id),
            'dense_exact': exact_ranks.get(best_rel_id),
            'dense_ivf': ivf_ranks.get(best_rel_id),
            'clip_image': clip_ranks.get(best_rel_id),
            'fused': fused_ranks.get(best_rel_id),
            'system_final': final_ranks.get(best_rel_id),
        },
        'first_lost_stage': stage,
    }


def finalize_evaluation(
    run_paths: list[str | Path],
    queries_path: str | Path,
    qrels_path: str | Path,
    comparisons_path: str | Path,
    traces_path: str | Path,
    output_dir: str | Path,
    split: str = 'test',
    clip_focus_mode: str = 'clip_both',
) -> dict:
    """Run final evaluation, paired significance tests, CLIP exploratory deltas, and 5-failure error analysis."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    queries = select_queries(load_queries(queries_path), split)
    runs = load_runs(run_paths)
    grades = load_qrels(qrels_path)
    systems = sorted({system for system, qid in runs if qid in queries})

    summary = evaluate(runs, grades, queries, systems, depth=50, output=out_dir)

    # Per-type summary slices (quote vs situation)
    per_query_rows = []
    with (out_dir / 'metrics_per_query.tsv').open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f, delimiter='\t')
        per_query_rows = list(reader)

    by_sys_q: dict[str, dict[str, float]] = defaultdict(dict)
    slice_groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in per_query_rows:
        if row['split'] == split:
            by_sys_q[row['system']][row['query_id']] = float(row['ndcg_at_10'])
            slice_groups[(row['system'], row['query_type'])].append(row)

    slice_rows = []
    for (system, qtype), group in sorted(slice_groups.items()):
        slice_rows.append((
            system,
            qtype,
            len(group),
            statistics.mean(float(r['ndcg_at_10']) for r in group),
            statistics.mean(float(r['ap']) for r in group),
            statistics.mean(float(r['rr']) for r in group),
            sum(int(r['known_relevant']) == 0 for r in group),
        ))
    write_tsv(
        out_dir / 'metrics_by_type.tsv',
        ('system', 'query_type', 'queries', 'ndcg_at_10', 'map', 'mrr', 'queries_without_relevant'),
        slice_rows,
    )

    # Planned paired significance tests (when all 5 planned systems are present)
    comp_count = None
    spec = read_toml(comparisons_path)
    required_comp_systems = {pair[k] for pair in spec['comparisons'] for k in ('candidate', 'baseline')}
    if required_comp_systems.issubset(by_sys_q.keys()):
        comp_count = run_comparisons(out_dir / 'metrics_per_query.tsv', spec, split, out_dir / 'statistics')

    # Exploratory CLIP deltas vs final (descriptive only, no significance claims)
    exploratory_clip = {}
    if 'final' in by_sys_q:
        for mode in CLIP_RUN_MODES:
            if mode in by_sys_q:
                deltas = [by_sys_q[mode][qid] - by_sys_q['final'][qid] for qid in sorted(queries)]
                exploratory_clip[mode] = {
                    'mean_delta_ndcg_at_10': round(statistics.mean(deltas), 6),
                    'wins': sum(d > 0 for d in deltas),
                    'ties': sum(d == 0 for d in deltas),
                    'losses': sum(d < 0 for d in deltas),
                    'per_query_deltas': {qid: round(d, 6) for qid, d in zip(sorted(queries), deltas)},
                }

    # Reproducible 5-failure error analysis:
    # Up to 3 genuine `final` regressions vs `bm25`, filled by lowest absolute `final` nDCG@10.
    # Remaining slots (to 5): genuine CLIP regressions vs `final` (delta < -0.05 and nDCG < 0.70),
    # then filled by remaining lowest absolute `final` nDCG@10 queries.
    traces_by_q = {}
    if Path(traces_path).is_file():
        for line in Path(traces_path).read_text(encoding='utf-8').splitlines():
            if line.strip():
                obj = json.loads(line)
                traces_by_q[obj['query_id']] = obj

    by_query_qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for (qid, mid), grade in grades.items():
        by_query_qrels[qid][mid] = grade

    failures = []
    used_qids = set()
    if 'final' in by_sys_q and 'bm25' in by_sys_q:
        final_regressions = sorted(
            [qid for qid in queries if by_sys_q['final'][qid] < by_sys_q['bm25'][qid]],
            key=lambda qid: (by_sys_q['final'][qid] - by_sys_q['bm25'][qid], by_sys_q['final'][qid], qid),
        )
        lowest_final = sorted(
            [qid for qid in queries if qid not in final_regressions],
            key=lambda qid: (by_sys_q['final'][qid], qid),
        )
        final_picks = (final_regressions + lowest_final)[:3]
        for qid in final_picks:
            used_qids.add(qid)
            top_hit = runs[('final', qid)][0].meme_id if runs.get(('final', qid)) else None
            entry = _diagnose_query_failure(
                qid, queries[qid].query, queries[qid].query_type, 'final',
                top_hit, by_query_qrels[qid], traces_by_q.get(qid, {}),
                ndcg_at_10=by_sys_q['final'][qid],
            )
            delta = by_sys_q['final'][qid] - by_sys_q['bm25'][qid]
            entry['selection_reason'] = 'worst_final_minus_bm25' if delta < 0 else 'lowest_final_ndcg'
            entry['delta_final_minus_bm25'] = round(delta, 6)
            failures.append(entry)

    remaining = [qid for qid in queries if qid not in used_qids]
    target_sys = clip_focus_mode if clip_focus_mode in by_sys_q else ('clip_rerank' if 'clip_rerank' in by_sys_q else 'final')
    slots_left = max(0, 5 - len(failures))
    clip_picks: list[tuple[str, str, str]] = []
    if target_sys != 'final' and 'final' in by_sys_q:
        clip_regressions = sorted(
            [
                qid for qid in remaining
                if (by_sys_q[target_sys][qid] - by_sys_q['final'][qid]) < -0.05
                and by_sys_q[target_sys][qid] < 0.70
            ],
            key=lambda qid: (by_sys_q[target_sys][qid] - by_sys_q['final'][qid], by_sys_q[target_sys][qid], qid),
        )
        for qid in clip_regressions[:slots_left]:
            clip_picks.append((qid, target_sys, f'worst_{target_sys}_minus_final'))

    picked_qids = used_qids | {qid for qid, _, _ in clip_picks}
    if len(clip_picks) < slots_left:
        fallback_sys = 'final' if 'final' in by_sys_q else target_sys
        fallback_qids = sorted(
            [qid for qid in queries if qid not in picked_qids],
            key=lambda qid: (by_sys_q.get(fallback_sys, {}).get(qid, 0.0), qid),
        )
        for qid in fallback_qids[: slots_left - len(clip_picks)]:
            clip_picks.append((qid, fallback_sys, 'lowest_final_ndcg' if fallback_sys == 'final' else f'lowest_{fallback_sys}_ndcg'))

    for qid, sys_name, reason in clip_picks:
        top_hit = runs[(sys_name, qid)][0].meme_id if runs.get((sys_name, qid)) else None
        entry = _diagnose_query_failure(
            qid, queries[qid].query, queries[qid].query_type, sys_name,
            top_hit, by_query_qrels[qid], traces_by_q.get(qid, {}),
            ndcg_at_10=by_sys_q.get(sys_name, {}).get(qid),
        )
        entry['selection_reason'] = reason
        if sys_name != 'final' and 'final' in by_sys_q:
            entry['delta_vs_final'] = round(by_sys_q[sys_name][qid] - by_sys_q['final'][qid], 6)
        elif 'bm25' in by_sys_q and sys_name == 'final':
            entry['delta_final_minus_bm25'] = round(by_sys_q['final'][qid] - by_sys_q['bm25'][qid], 6)
        failures.append(entry)

    write_json(out_dir / 'exploratory_clip_deltas.json', exploratory_clip)
    write_json(out_dir / 'error_analysis.json', failures)
    return {
        'summary': summary,
        'comparisons': comp_count,
        'exploratory_clip': exploratory_clip,
        'error_analysis_count': len(failures),
    }


def reproduce_full(config_path: str | Path, prepare_only: bool = False) -> dict:
    """Clean one-command pipeline for neural/final TOML configs."""
    build_summary = build_all_indexes(config_path, force=False)
    config = read_toml(config_path)
    eval_cfg = config['evaluation']
    out_dir = Path(eval_cfg['output'])
    ivf_summary = benchmark_ivf(
        config_path,
        out_dir / 'ivf',
        nprobes=(1, 2, 4, 8, 16, 32, 64),
        seed=int(eval_cfg['seed']),
    )
    test_summary = run_test_suite(config_path, out_dir)
    result = {
        'build': {'documents': build_summary['documents'], 'ivf_clusters': config['ivf']['n_clusters']},
        'ivf': {
            'exact_parity_verified_at_nprobe': ivf_summary['exact_parity_verified_at_nprobe'],
            'chosen_nprobe_on_dev': ivf_summary['chosen_nprobe'],
            'memory_total_bytes': ivf_summary['memory_bytes']['total_bytes'],
            'output_dir': str(out_dir / 'ivf'),
        },
        'test_run': {
            'systems': test_summary['systems'],
            'queries': test_summary['queries'],
            'pool_test_new_pairs': test_summary['pool_test_new_pairs'],
            'pool_test_blind_all_pairs': test_summary['pool_test_blind_all_pairs'],
        },
    }
    qrels_path = Path(eval_cfg['qrels'])
    if not prepare_only and qrels_path.is_file():
        result['finalized'] = finalize_evaluation(
            [out_dir / 'runs.tsv'],
            eval_cfg['queries'],
            qrels_path,
            eval_cfg['comparisons'],
            out_dir / 'stage_traces.jsonl',
            out_dir,
            split='test',
        )
    else:
        result['status'] = 'prepared_awaiting_manual_qrels'
    return result
