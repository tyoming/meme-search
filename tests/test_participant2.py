import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from meme_search.bm25 import Match
from meme_search.dense import DenseExactIndex, normalize_rows, validate_unit_vectors
from meme_search.engine import ALL_MODES, SearchEngine
from meme_search.experiments import finalize_evaluation, select_dev_params
from meme_search.formats import QUERY_FIELDS, QREL_FIELDS, RUN_FIELDS, write_tsv
from meme_search.fusion import rrf_fuse, visual_rank_fuse, weighted_minmax_fuse
from meme_search.ivf import IVFIndex, find_boundary_miss
from meme_search.optimization import (
    FlatFP16Index,
    IVFPQIndex,
    IVFSQ8Index,
    PCACompressedIndex,
    ScalarQuantizedIndex,
)
from meme_search.reranker import CrossEncoderReranker
from meme_search.ranking_explorer import candidate_rows


class MockMiniLMEncoder:
    def encode_query(self, query: str):
        if not query.strip():
            return None
        vec = np.zeros(8, dtype=np.float32)
        for ch in query.lower():
            vec[ord(ch) % 8] += 1.0
        return normalize_rows(vec)


class MockClipEncoder:
    def encode_query(self, query: str):
        if not query.strip():
            return None
        vec = np.zeros(8, dtype=np.float32)
        for idx, ch in enumerate(query.lower()):
            vec[(ord(ch) + idx) % 8] += 1.0
        return normalize_rows(vec)


class MockCrossEncoder:
    def __init__(self, scores_by_id: dict[str, float]):
        self.scores_by_id = scores_by_id

    def predict(self, pairs, batch_size=32, show_progress_bar=False):
        return np.array([self.scores_by_id.get(doc_text, 0.0) for _, doc_text in pairs], dtype=np.float32)


class DenseAndIVFTests(unittest.TestCase):
    def test_dense_exact_neighbors_ties_short_list_and_validation(self):
        vecs = normalize_rows(np.array([
            [1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0],
            [0.8, 0.6, 0.0],  # exact tie with row 1
            [0.0, 1.0, 0.0],
        ], dtype=np.float32))
        ids = ['m_z', 'm_b', 'm_a', 'm_y']
        idx = DenseExactIndex(vecs, ids)
        hits = idx.search_vector(np.array([1.0, 0.0, 0.0], dtype=np.float32), limit=10)
        self.assertEqual([h.meme_id for h in hits], ['m_z', 'm_a', 'm_b', 'm_y'])
        self.assertEqual([h.rank for h in hits], [1, 2, 3, 4])

        with self.assertRaises(ValueError):
            validate_unit_vectors(np.array([[np.nan, 1.0]], dtype=np.float32))
        with self.assertRaises(ValueError):
            idx.search_vector(np.array([0.0, 0.0, 0.0], dtype=np.float32))
        with self.assertRaises(ValueError):
            idx.search_vector(np.array([np.inf, 0.0, 0.0], dtype=np.float32))

    def test_ivf_full_probe_matches_exact_and_detects_boundary_miss(self):
        rng = np.random.default_rng(20260605)
        vecs = normalize_rows(rng.normal(size=(80, 16)).astype(np.float32))
        # Inject an exact tie pair at rows 0 and 1
        vecs[1] = vecs[0]
        ids = [f'm{i:03d}' for i in range(80)]

        exact = DenseExactIndex(vecs, ids)
        ivf = IVFIndex.build(vecs, ids, n_clusters=8, seed=20260605, n_init=5)

        mem = ivf.memory_bytes()
        self.assertEqual(mem['vectors_bytes'], vecs.nbytes)
        self.assertGreater(mem['total_bytes'], mem['vectors_bytes'])

        for q_seed in range(5):
            q = normalize_rows(rng.normal(size=16).astype(np.float32))
            e50 = exact.search_vector(q, limit=50)
            i50, stats = ivf.search_vector(q, limit=50, nprobe=8)
            self.assertEqual([h.meme_id for h in e50], [h.meme_id for h in i50])
            self.assertEqual([h.meme_id for h in e50[:10]], [h.meme_id for h in i50[:10]])
            self.assertEqual(stats['centroid_comparisons'], 8)
            self.assertEqual(stats['doc_comparisons'], 80)

        with tempfile.TemporaryDirectory() as tmp:
            ivf.save(tmp)
            reloaded = IVFIndex.load(tmp, vecs, ids)
            q = normalize_rows(rng.normal(size=16).astype(np.float32))
            a, _ = ivf.search_vector(q, limit=10, nprobe=3)
            b, _ = reloaded.search_vector(q, limit=10, nprobe=3)
            self.assertEqual(a, b)

        # Find at least one boundary miss with nprobe=1 across probes
        misses = [
            find_boundary_miss(exact, ivf, normalize_rows(rng.normal(size=16).astype(np.float32)), f'q{i}', nprobe=1, k=10)
            for i in range(10)
        ]
        self.assertTrue(any(m is not None for m in misses))

    def test_pca_fp16_sq8_and_ivfpq_compression_indexes(self):
        rng = np.random.default_rng(20260605)
        raw = normalize_rows(rng.normal(size=(160, 32)).astype(np.float32))
        ids = [f'm{i:03d}' for i in range(160)]
        q = normalize_rows((raw[0] + 0.05 * rng.normal(size=32)).astype(np.float32))

        exact = DenseExactIndex(raw, ids)
        exact_top10 = {h.meme_id for h in exact.search_vector(q, limit=10)}
        base_vec_bytes = raw.nbytes

        pca = PCACompressedIndex.fit(raw, ids, n_components=16)
        self.assertEqual(pca.memory_bytes()['vectors_bytes'], base_vec_bytes // 2)
        pca_top10 = {h.meme_id for h in pca.search_vector(q, limit=10)}
        self.assertGreaterEqual(len(pca_top10 & exact_top10) / 10.0, 0.5)

        pca_uncentered = PCACompressedIndex.fit(raw, ids, n_components=16, center=False)
        self.assertEqual(pca_uncentered.memory_bytes()['vectors_bytes'], base_vec_bytes // 2)
        self.assertGreaterEqual(len({h.meme_id for h in pca_uncentered.search_vector(q, limit=10)} & exact_top10) / 10.0, 0.5)

        fp16 = FlatFP16Index.build(raw, ids)
        self.assertEqual(fp16.memory_bytes()['vectors_bytes'], base_vec_bytes // 2)
        self.assertEqual([h.meme_id for h in fp16.search_vector(q, limit=10)], [h.meme_id for h in exact.search_vector(q, limit=10)])

        sq8 = ScalarQuantizedIndex.build(raw, ids)
        self.assertEqual(sq8.memory_bytes()['vectors_bytes'], base_vec_bytes // 4)
        sq8_top10 = {h.meme_id for h in sq8.search_vector(q, limit=10)}
        self.assertGreaterEqual(len(sq8_top10 & exact_top10) / 10.0, 0.9)

        ivf = IVFIndex.build(raw, ids, n_clusters=8, seed=20260605, n_init=3)
        ivf_sq8 = IVFSQ8Index.from_ivf(ivf, raw)
        self.assertLess(ivf_sq8.memory_bytes()['total_bytes'], ivf.memory_bytes()['total_bytes'])
        ivf_sq8_hits, _ = ivf_sq8.search_vector(q, limit=10, nprobe=8)
        self.assertEqual({h.meme_id for h in ivf_sq8_hits}, sq8_top10)

        ivf_pq = IVFPQIndex.build_from_ivf(ivf, raw, m_subspaces=8, k_centroids=32, seed=20260605, n_init=2)
        self.assertLess(ivf_pq.memory_bytes()['codes_bytes'], ivf_sq8.memory_bytes()['vectors_bytes'])
        pq_hits, _ = ivf_pq.search_vector(q, limit=10, nprobe=8)
        self.assertEqual(len(pq_hits), 10)
        self.assertEqual(pq_hits[0].meme_id, 'm000')
        pq_rerank_hits, r_stats = ivf_pq.search_vector_rerank(q, raw, limit=10, nprobe=8, rerank_k=40)
        self.assertEqual(len(pq_rerank_hits), 10)
        self.assertGreaterEqual(
            len({h.meme_id for h in pq_rerank_hits} & exact_top10),
            len({h.meme_id for h in pq_hits} & exact_top10),
        )
        self.assertEqual(r_stats['rerank_k'], 40)

    def test_chart_generation_smoke(self):
        from meme_search.charts import plot_vector_spectrum

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            analytics = root / 'vector_analytics.json'
            analytics.write_text(json.dumps({
                'minilm_384d': {'effective_rank': 200.0, 'mean_vector_norm': 0.33, 'cumulative_variance_ratio': {'64': 0.55, '128': 0.76, '384': 1.0}},
                'clip_b_512d': {'effective_rank': 220.0, 'mean_vector_norm': 0.67, 'cumulative_variance_ratio': {'64': 0.56, '128': 0.71, '512': 1.0}},
            }), encoding='utf-8')
            pca_tsv = root / 'pca.tsv'
            write_tsv(
                pca_tsv,
                ('space', 'projection', 'target_dim', 'energy_retained', 'vectors_bytes', 'total_bytes', 'vector_compression_ratio', 'ann_recall_at_10', 'ndcg_at_10', 'judged_top10', 'top10_total', 'p50_ms'),
                [
                    ('minilm_384d', 'centered_pca', 64, 0.55, 100, 110, 6.0, 0.47, 0.30, 10, 20, 0.1),
                    ('minilm_384d', 'exact', 384, 1.0, 600, 610, 1.0, 1.0, 0.51, 20, 20, 0.1),
                    ('clip_b_512d', 'uncentered_svd', 64, 0.75, 100, 110, 8.0, 0.17, 0.17, 5, 20, 0.1),
                    ('clip_b_512d', 'exact', 512, 1.0, 800, 810, 1.0, 1.0, 0.56, 20, 20, 0.1),
                ],
            )
            out_img = plot_vector_spectrum(analytics, pca_tsv, root / 'vec.png')
            self.assertTrue(out_img.is_file() and out_img.stat().st_size > 1000)


class FusionAndRerankTests(unittest.TestCase):
    def test_rrf_hand_calculation_and_weighted_minmax(self):
        bm25 = [Match('a', 1, 10.0), Match('b', 2, 5.0)]
        dense = [Match('b', 1, 0.9), Match('a', 2, 0.7), Match('c', 3, 0.5)]
        fused = rrf_fuse([bm25, dense], k=60)
        by_id = {h.meme_id: h.score for h in fused}
        self.assertAlmostEqual(by_id['a'], 1 / 61 + 1 / 62)
        self.assertAlmostEqual(by_id['b'], 1 / 62 + 1 / 61)
        self.assertAlmostEqual(by_id['c'], 1 / 63)
        # Tie between 'a' and 'b' broken lexicographically by meme_id
        self.assertEqual([h.meme_id for h in fused], ['a', 'b', 'c'])

        # Constant branch gets 1.0 for every present item, absent gets 0.0
        const_branch = [Match('x', 1, 3.0), Match('y', 2, 3.0)]
        other_branch = [Match('y', 1, 10.0), Match('z', 2, 2.0)]
        weighted = weighted_minmax_fuse(const_branch, other_branch, weight_a=0.5)
        w_map = {h.meme_id: h.score for h in weighted}
        self.assertAlmostEqual(w_map['y'], 1.0)
        self.assertAlmostEqual(w_map['x'], 0.5)
        self.assertAlmostEqual(w_map['z'], 0.0)

    def test_visual_rank_fuse_zero_visual_matches_ce_order(self):
        prefix = [Match('d3', 1, 0.03), Match('d1', 2, 0.02), Match('d2', 3, 0.01)]
        ce_scores = {'d3': 0.5, 'd1': 2.0, 'd2': 2.0}  # d1 before d2 by prefix order
        clip_scores = {'d3': 0.9, 'd1': 0.1, 'd2': 0.5}
        ce_only = visual_rank_fuse(prefix, ce_scores, clip_scores, k=60, include_visual=False)
        self.assertEqual([h.meme_id for h in ce_only], ['d1', 'd2', 'd3'])
        with_vis = visual_rank_fuse(prefix, ce_scores, clip_scores, k=60, include_visual=True)
        # d3 (1/63+1/61, orig_pos=0) ties d1 (1/61+1/63, orig_pos=1) > d2 (1/62+1/62)
        self.assertEqual([h.meme_id for h in with_vis], ['d3', 'd1', 'd2'])
        # Clear flip without ties: d2 gets r_ce=2, r_img=1 -> 1/62+1/61 beats d1 (1/61+1/63)
        clip_scores_flip = {'d3': 0.5, 'd1': 0.1, 'd2': 0.9}
        flipped = visual_rank_fuse(prefix, ce_scores, clip_scores_flip, k=60, include_visual=True)
        self.assertEqual([h.meme_id for h in flipped], ['d2', 'd1', 'd3'])

    def test_reranker_prefix_only_ties_and_limit_consistency(self):
        from meme_search.formats import Document

        docs = {f'm{i}': Document(f'm{i}', f'm{i}.jpg', f'text_{i}') for i in range(6)}
        candidates = [Match(f'm{i}', i + 1, 1.0 / (i + 1)) for i in range(6)]
        reranker = CrossEncoderReranker(cache_path=None)
        reranker._model = MockCrossEncoder({'text_0': 1.0, 'text_1': 5.0, 'text_2': 5.0, 'text_3': 0.1})

        full, diag = reranker.rerank('q', candidates, docs, prefix_depth=4, limit=6, use_cache=False)
        # m1 and m2 tie at 5.0 -> preserve RRF order (m1 before m2); m4 and m5 untouched tail
        self.assertEqual([h.meme_id for h in full], ['m1', 'm2', 'm0', 'm3', 'm4', 'm5'])
        self.assertEqual([h.rank for h in full], [1, 2, 3, 4, 5, 6])
        self.assertEqual(diag['ties_in_prefix'], 1)
        sub, _ = reranker.rerank('q', candidates, docs, prefix_depth=4, limit=3, use_cache=False)
        self.assertEqual([h.meme_id for h in sub], [h.meme_id for h in full[:3]])


class EngineAndWorkflowTests(unittest.TestCase):
    def _make_mock_engine(self, root: Path) -> SearchEngine:
        corpus_path = root / 'corpus.jsonl'
        lines = []
        for i in range(30):
            text = f'alpha beta meme_{i}' if i < 20 else f'gamma delta meme_{i}'
            lines.append(json.dumps({'meme_id': f'm{i:02d}', 'image_path': f'thumbnails/m{i:02d}.jpg', 'text': text}))
        corpus_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')

        cfg = {
            'corpus': {'manifest': str(corpus_path)},
            'bm25': {'k1': 1.2, 'b': 0.75},
            'ivf': {'n_clusters': 4, 'nprobe': 2, 'seed': 20260605},
            'fusion': {'rrf_k': 60, 'branch_depth': 25, 'bm25_weight': 0.5},
            'reranker': {'prefix_depth': 10},
            'clip': {'variant': 'A'},
        }
        engine = SearchEngine(cfg, corpus_path=corpus_path)

        rng = np.random.default_rng(20260605)
        ids = [f'm{i:02d}' for i in range(30)]
        minilm_vecs = normalize_rows(rng.normal(size=(30, 8)).astype(np.float32))
        clip_vecs = normalize_rows(rng.normal(size=(30, 8)).astype(np.float32))

        engine._minilm_encoder = MockMiniLMEncoder()
        engine._minilm_vectors = minilm_vecs
        engine._minilm_ids = ids
        engine._dense_exact = DenseExactIndex(minilm_vecs, ids)
        engine._ivf = IVFIndex.build(minilm_vecs, ids, n_clusters=4, seed=20260605, n_init=3)

        engine._clip_encoder = MockClipEncoder()
        engine._clip_indexes['A'] = DenseExactIndex(clip_vecs, ids)

        reranker = CrossEncoderReranker(cache_path=None)
        reranker._model = MockCrossEncoder({
            engine.documents[mid].text: float(30 - idx) / 10.0 for idx, mid in enumerate(ids)
        })
        engine._reranker = reranker
        return engine

    def test_all_modes_empty_queries_and_clip_rerank_full_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = self._make_mock_engine(Path(tmp))
            for mode in ALL_MODES:
                self.assertEqual(engine.search('', mode=mode, limit=10), [])
                self.assertEqual(engine.search('   ', mode=mode, limit=10), [])

                # Lexical-miss query (BM25 empty, neural branches non-empty)
                miss_hits = engine.search('qzxx_unseen', mode=mode, limit=10)
                if mode == 'bm25':
                    self.assertEqual(miss_hits, [])
                else:
                    self.assertTrue(len(miss_hits) > 0)

                hits25 = engine.search('alpha meme', mode=mode, limit=25)
                hits10 = engine.search('alpha meme', mode=mode, limit=10)
                self.assertEqual([h.meme_id for h in hits10], [h.meme_id for h in hits25[:10]])
                self.assertEqual([h.rank for h in hits25], list(range(1, len(hits25) + 1)))
                self.assertEqual(len({h.meme_id for h in hits25}), len(hits25))

            # Verify clip_rerank scores ALL 10 prefix candidates even when CLIP top-N excludes them
            res = engine.search_with_trace('alpha meme', mode='clip_rerank', limit=25, query_id='q_test')
            prefix_ids = [h.meme_id for h in res.stages['fused'][:10]]
            self.assertEqual(set(res.diagnostics['visual_prefix_clip_scores'].keys()), set(prefix_ids))

            # Verify clip_rerank_shuffled is deterministic for a given query_id
            shuf1 = engine.search('alpha meme', mode='clip_rerank_shuffled', limit=10)
            shuf2 = engine.search('alpha meme', mode='clip_rerank_shuffled', limit=10)
            self.assertEqual(shuf1, shuf2)

    def test_explorer_reports_clip_branch_and_only_ranks_scored_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = self._make_mock_engine(Path(tmp))
            trace = engine.search_with_trace('alpha meme', mode='clip_both', limit=12)
            rows = candidate_rows(trace, rrf_k=60)

        expected_candidates = {
            hit.meme_id
            for stage in ('bm25', 'dense_ivf', 'clip_image')
            for hit in trace.stages[stage]
        }
        self.assertEqual({row['meme_id'] for row in rows}, expected_candidates)
        self.assertEqual([row['meme_id'] for row in rows[:12]], [hit.meme_id for hit in trace.matches])

        ranks_by_id = {row['meme_id']: row['ranks'] for row in rows}
        for hit in trace.stages['clip_image']:
            self.assertEqual(ranks_by_id[hit.meme_id]['clip_image'], hit.rank)
        self.assertEqual(sorted(ranks['fused'] for ranks in ranks_by_id.values()), list(range(1, len(rows) + 1)))
        for stage in ('reranked', 'clip_reranked', 'final_rrf'):
            rerank_ranks = sorted(ranks[stage] for ranks in ranks_by_id.values() if ranks[stage] is not None)
            self.assertEqual(rerank_ranks, list(range(1, 11)))
        for hit in trace.stages['visual_reranked'][10:]:
            ranks = ranks_by_id[hit.meme_id]
            self.assertIsNone(ranks['final_rrf'])
            self.assertIsNone(ranks['reranked'])
            self.assertIsNone(ranks['clip_reranked'])
        for row in rows[len(trace.stages['fused']):]:
            self.assertGreater(row['ranks']['fused'], len(trace.stages['fused']))
            self.assertIsNone(row['ranks']['final_rrf'])

    def test_lazy_imports_for_bm25_only(self):
        code = (
            "import sys; from meme_search.engine import SearchEngine; "
            "print('torch' in sys.modules or 'onnxruntime' in sys.modules or 'sklearn' in sys.modules)"
        )
        proc = subprocess.run(
            [sys.executable, '-c', code],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(proc.stdout.strip(), 'False')

    def test_select_dev_and_finalize_pipeline_on_fixtures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            queries_path = root / 'queries.tsv'
            write_tsv(
                queries_path,
                QUERY_FIELDS,
                [(f'q{i}', f'query {i}', 'quote' if i < 3 else 'situation', 'test') for i in range(6)],
            )
            systems = ['bm25', 'dense_exact', 'hybrid_rrf', 'final', 'final_weighted', 'clip_rerank']
            run_rows = []
            qrels_rows = []
            trace_lines = []
            for qi in range(6):
                qid = f'q{qi}'
                # Make final better on most queries, worse on q0, and clip_rerank worse on q3
                qrels_rows.extend([(qid, 'm0', 2), (qid, 'm1', 1), (qid, 'm2', 0)])
                orders = {
                    'bm25': ['m0', 'm1', 'm2'] if qi == 0 else ['m2', 'm1', 'm0'],
                    'dense_exact': ['m0', 'm2', 'm1'],
                    'hybrid_rrf': ['m1', 'm0', 'm2'],
                    'final': ['m2', 'm1', 'm0'] if qi == 0 else ['m0', 'm1', 'm2'],
                    'final_weighted': ['m1', 'm2', 'm0'],
                    'clip_rerank': ['m2', 'm1', 'm0'] if qi == 3 else ['m0', 'm1', 'm2'],
                }
                for sys_name in systems:
                    for rank, mid in enumerate(orders[sys_name], 1):
                        run_rows.append((sys_name, qid, mid, rank, 1.0 / rank))
                trace_lines.append(json.dumps({
                    'query_id': qid,
                    'bm25': {'matches': [{'meme_id': m, 'rank': r, 'score': 1.0} for r, m in enumerate(orders['bm25'], 1)]},
                    'dense_exact': {'matches': [{'meme_id': m, 'rank': r, 'score': 1.0} for r, m in enumerate(orders['dense_exact'], 1)]},
                    'final': {
                        'matches': [{'meme_id': m, 'rank': r, 'score': 1.0} for r, m in enumerate(orders['final'], 1)],
                        'stages': {
                            'dense_ivf': [{'meme_id': 'm0', 'rank': 1, 'score': 0.9}],
                            'fused': [{'meme_id': 'm2', 'rank': 1, 'score': 0.03}, {'meme_id': 'm0', 'rank': 2, 'score': 0.02}],
                        },
                    },
                    'clip_rerank': {
                        'matches': [{'meme_id': m, 'rank': r, 'score': 1.0} for r, m in enumerate(orders['clip_rerank'], 1)],
                        'stages': {'dense_ivf': [], 'fused': []},
                    },
                }))
            runs_path = root / 'runs.tsv'
            qrels_path = root / 'qrels.tsv'
            traces_path = root / 'traces.jsonl'
            write_tsv(runs_path, RUN_FIELDS, run_rows)
            write_tsv(qrels_path, QREL_FIELDS, qrels_rows)
            traces_path.write_text('\n'.join(trace_lines) + '\n', encoding='utf-8')

            out_dir = root / 'out'
            res = finalize_evaluation(
                [runs_path], queries_path, qrels_path, 'configs/comparisons.toml', traces_path, out_dir, split='test',
            )
            self.assertEqual(res['comparisons'], 5)
            self.assertEqual(res['error_analysis_count'], 5)
            self.assertTrue((out_dir / 'statistics/comparisons.tsv').is_file())
            self.assertTrue((out_dir / 'error_analysis.json').is_file())

            # Test select_dev_params
            dev_runs_path = root / 'dev_runs.tsv'
            dev_rows = []
            for sys_name in ('final_weighted_025', 'final_weighted_050', 'final_weighted_075', 'clip_image_a', 'clip_image_b', 'final', 'clip_rerank'):
                for qi in range(6):
                    order = ['m0', 'm1', 'm2'] if sys_name in ('final_weighted_050', 'clip_image_a', 'clip_rerank') else ['m2', 'm1', 'm0']
                    for rank, mid in enumerate(order, 1):
                        dev_rows.append((sys_name, f'q{qi}', mid, rank, 1.0 / rank))
            write_tsv(dev_runs_path, RUN_FIELDS, dev_rows)
            sel = select_dev_params(dev_runs_path, queries_path, qrels_path, root / 'dev_sel', split='test')
            self.assertEqual(sel['chosen_bm25_weight'], 0.5)
            self.assertEqual(sel['chosen_clip_variant'], 'A')
            self.assertEqual(sel['chosen_clip_mode_for_demo'], 'clip_rerank')

    def test_error_analysis_selects_lowest_final_when_no_bm25_loss(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            queries_path = root / 'queries.tsv'
            write_tsv(
                queries_path,
                QUERY_FIELDS,
                [(f'q{i}', f'query {i}', 'quote' if i < 3 else 'situation', 'test') for i in range(6)],
            )
            systems = ['bm25', 'dense_exact', 'hybrid_rrf', 'final', 'final_weighted', 'clip_both']
            run_rows = []
            qrels_rows = []
            trace_lines = []
            # final has >= bm25 everywhere; q0, q1, q2 have lowest final scores;
            # q3 has a large clip_both regression vs final; q4, q5 are strong ties.
            for qi in range(6):
                qid = f'q{qi}'
                qrels_rows.extend([(qid, 'm0', 2), (qid, 'm1', 1), (qid, 'm2', 0)])
                final_order = ['m2', 'm1', 'm0'] if qi in (0, 1, 2) else ['m0', 'm1', 'm2']
                bm25_order = ['m2', 'm1', 'm0'] if qi in (0, 1, 2) else ['m2', 'm0', 'm1']
                clip_order = ['m2', 'm1', 'm0'] if qi == 3 else ['m0', 'm1', 'm2']
                orders = {
                    'bm25': bm25_order,
                    'dense_exact': ['m0', 'm2', 'm1'],
                    'hybrid_rrf': ['m1', 'm0', 'm2'],
                    'final': final_order,
                    'final_weighted': ['m1', 'm2', 'm0'],
                    'clip_both': clip_order,
                }
                for sys_name in systems:
                    for rank, mid in enumerate(orders[sys_name], 1):
                        run_rows.append((sys_name, qid, mid, rank, 1.0 / rank))
                trace_lines.append(json.dumps({
                    'query_id': qid,
                    'bm25': {'matches': [{'meme_id': m, 'rank': r, 'score': 1.0} for r, m in enumerate(bm25_order, 1)]},
                    'dense_exact': {'matches': [{'meme_id': m, 'rank': r, 'score': 1.0} for r, m in enumerate(orders['dense_exact'], 1)]},
                    'final': {
                        'matches': [{'meme_id': m, 'rank': r, 'score': 1.0} for r, m in enumerate(final_order, 1)],
                        'stages': {
                            'dense_ivf': [{'meme_id': 'm0', 'rank': 1, 'score': 0.9}],
                            'fused': [{'meme_id': 'm2', 'rank': 1, 'score': 0.03}, {'meme_id': 'm0', 'rank': 2, 'score': 0.02}],
                        },
                    },
                    'clip_both': {
                        'matches': [{'meme_id': m, 'rank': r, 'score': 1.0} for r, m in enumerate(clip_order, 1)],
                        'stages': {'dense_ivf': [], 'fused': []},
                    },
                }))
            runs_path = root / 'runs.tsv'
            qrels_path = root / 'qrels.tsv'
            traces_path = root / 'traces.jsonl'
            write_tsv(runs_path, RUN_FIELDS, run_rows)
            write_tsv(qrels_path, QREL_FIELDS, qrels_rows)
            traces_path.write_text('\n'.join(trace_lines) + '\n', encoding='utf-8')

            out_dir = root / 'out'
            res = finalize_evaluation(
                [runs_path], queries_path, qrels_path, 'configs/comparisons.toml', traces_path, out_dir, split='test',
            )
            self.assertEqual(res['error_analysis_count'], 5)
            analysis = json.loads((out_dir / 'error_analysis.json').read_text(encoding='utf-8'))
            self.assertEqual([item['query_id'] for item in analysis[:3]], ['q0', 'q1', 'q2'])
            self.assertTrue(all(item['selection_reason'] == 'lowest_final_ndcg' for item in analysis[:3]))
            self.assertEqual(analysis[3]['query_id'], 'q3')
            self.assertEqual(analysis[3]['system'], 'clip_both')
            self.assertEqual(analysis[3]['selection_reason'], 'worst_clip_both_minus_final')
            self.assertNotEqual(analysis[4]['first_lost_stage'], 'ranked_below_higher_error_in_top10')

    def test_web_server_search_smoke(self):
        import threading
        import urllib.request
        from meme_search.web import create_server

        with tempfile.TemporaryDirectory() as tmp:
            engine = self._make_mock_engine(Path(tmp))
            server = create_server(engine, port=0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f'http://127.0.0.1:{server.server_port}'
                with urllib.request.urlopen(f'{base}/', timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    body = resp.read().decode('utf-8')
                    self.assertIn('Meme Search', body)

                for mode in ('bm25', 'final'):
                    req = urllib.request.Request(
                        f'{base}/api/search',
                        data=json.dumps({'query': 'alpha meme', 'mode': mode}).encode('utf-8'),
                        headers={'Content-Type': 'application/json'},
                        method='POST',
                    )
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        self.assertEqual(resp.status, 200)
                        payload = json.loads(resp.read().decode('utf-8'))
                        self.assertTrue(len(payload['results']) > 0)
                        self.assertEqual(payload['results'][0]['rank'], 1)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


if __name__ == '__main__':
    unittest.main()
