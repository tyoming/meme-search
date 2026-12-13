import math
import tempfile
import unittest
from pathlib import Path

from meme_search.bm25 import BM25
from meme_search.evaluation import (
    PER_QUERY_FIELDS, evaluate, export_pool, merge_grades, score_ranking,
)
from meme_search.formats import Document, Query, RunRow, load_qrels, read_tsv, write_tsv
from meme_search.significance import STATS_FIELDS, compare, diagnostics, permutation_test


class BM25Tests(unittest.TestCase):
    def test_hand_calculation_and_repeated_terms(self):
        documents = {
            key: Document(key, f'{key}.jpg', text)
            for key, text in [('a', 'cat cat dog'), ('b', 'cat dog'), ('c', 'dog')]
        }
        search = BM25(documents).search
        results = search('CAT')
        self.assertEqual([hit.meme_id for hit in results], ['a', 'b'])
        self.assertAlmostEqual(results[0].score, math.log(1.6) * 4.4 / 3.65)
        self.assertAlmostEqual(results[1].score, math.log(1.6))
        self.assertEqual(search('Cat CAT cat'), results)
        self.assertEqual(search('qzxx'), [])
        self.assertEqual(search('!?'), [])

    def test_ties_follow_document_id(self):
        documents = {key: Document(key, f'{key}.jpg', 'cat') for key in ('b', 'a')}
        self.assertEqual([hit.meme_id for hit in BM25(documents).search('cat')], ['a', 'b'])


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.query = Query('q', 'cats', 'situation', 'test')
        self.run = [
            RunRow('bm25', 'q', name, rank, 1.0 / rank)
            for rank, name in enumerate('abc', 1)
        ]

    def test_graded_ndcg_and_ap_denominator(self):
        grades = {'a': 0, 'b': 2, 'c': 1, 'outside': 2}
        ndcg, ap, rr, *_ = score_ranking(self.run, grades, 50)
        self.assertAlmostEqual(ndcg, (3 / math.log2(3) + 0.5) / (3.5 + 3 / math.log2(3)))
        self.assertEqual((ap, rr), (0.25, 0.5))

    def test_pool_deduplicates_and_detects_conflicts(self):
        another = [RunRow('other', 'q', 'b', 1, 0.5), RunRow('other', 'q', 'd', 2, 0.4)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'pool.tsv'
            kinds = {('bm25', 'q'): self.run, ('other', 'q'): another}
            known = {('q', 'a'): 0}
            self.assertEqual(export_pool(path, kinds, {'q': self.query}, known, 20260605), 3)
            self.assertEqual(load_qrels(path, allow_blank=True), dict.fromkeys([('q', m) for m in 'bcd']))
            with self.assertRaisesRegex(ValueError, 'conflicting grades'):
                merge_grades([known, {('q', 'a'): 2}], path)
            self.assertEqual(merge_grades([known, {('q', 'b'): 2, ('q', 'c'): None}], path), 2)
            self.assertEqual(load_qrels(path), {('q', 'a'): 0, ('q', 'b'): 2})

    def test_absent_system_cannot_be_scored_as_zero(self):
        runs = {('bm25', 'q'): self.run}
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'no rankings.*bm52'):
                evaluate(runs, {}, {'q': self.query}, ['bm52'], 50, tmp)

    def test_missing_top10_fails_and_empty_query_counts(self):
        runs = {('bm25', 'q'): self.run}
        queries = {'q': self.query, 'empty': Query('empty', 'test', 'quote', 'test')}
        grades = {('q', 'a'): 0, ('q', 'b'): 2}
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, '1 top-10 pairs are missing'):
                evaluate(runs, grades, queries, ['bm25'], 50, tmp)
            grades['q', 'c'] = 1
            summary, = evaluate(runs, grades, queries, ['bm25'], 50, tmp)
            self.assertEqual(summary['empty_rankings'], 1)
            self.assertEqual(summary['queries_without_relevant'], 1)
            self.assertEqual(summary['map'], 0.25)


class SignificanceTests(unittest.TestCase):
    def test_exact_and_monte_carlo(self):
        self.assertEqual(permutation_test([0, 0]), (1.0, 'exact', 1))
        self.assertEqual(permutation_test([1, 1, 1, 1, 0]), (0.125, 'exact', 16))
        deltas = [1.0] * 17
        result = permutation_test(deltas, permutations=1000)
        self.assertEqual(result, permutation_test(deltas, permutations=1000))
        self.assertEqual(result[1:], ('monte_carlo', 1000))
        self.assertGreaterEqual(result[0], 1 / 1001)
        self.assertEqual(diagnostics([0, 0, 0], True), (0.0, 0.0, 1.0, 1.0))

    def test_comparison_table_and_bonferroni(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            values = {'bm25': 0, 'final': 1, 'dense_exact': 1, 'hybrid_rrf': 0, 'final_weighted': 0}
            rows = [
                (system, f'q{i}', 'quote', 'test', score, 0, 0, 10, 10, 0, 1, 1)
                for system, score in values.items()
                for i in range(6)
            ]
            write_tsv(root / 'metrics.tsv', PER_QUERY_FIELDS, rows)
            from meme_search.__main__ import read_config
            spec = read_config('configs/comparisons.toml')
            self.assertEqual(compare(root / 'metrics.tsv', spec, 'test', root), 5)
            results = [dict(zip(STATS_FIELDS, row)) for row in read_tsv(root / 'comparisons.tsv', STATS_FIELDS)]
            self.assertEqual(results[0]['p_adjusted'], '0.03125')
            self.assertEqual(results[0]['reject'], 'True')
            self.assertEqual(results[1]['p_adjusted'], '0.125')
            self.assertEqual(results[1]['reject'], 'False')


if __name__ == '__main__':
    unittest.main()
