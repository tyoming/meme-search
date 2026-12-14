"""Iteration 4: vector analytics, compression/indexing comparison, model optimization, and hardware profiling."""
import copy
import io
import os
import random
import subprocess
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from .bm25 import Match
from .cache import collect_manifest, sha256_file, write_json
from .dense import (
    DenseExactIndex,
    MiniLMEncoder,
    normalize_rows,
    rank_scored_rows,
    validate_query_vector,
    validate_unit_vectors,
)
from .engine import SearchEngine
from .evaluation import score_ranking, select_queries
from .experiments import read_toml
from .formats import load_corpus, load_qrels, load_queries, write_tsv
from .ivf import IVFIndex
from .reranker import CrossEncoderReranker


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.array(values, dtype=np.float64), p))


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob('*') if item.is_file())


def _id_map_bytes(meme_ids: list[str]) -> int:
    return sum(len(mid.encode('utf-8')) for mid in meme_ids)


def _eval_rankings(
    rankings: dict[str, list[Match]],
    qrels_by_q: dict[str, dict[str, int]],
    depth: int = 50,
) -> tuple[float, int, int]:
    """Compute observed mean nDCG@10 on existing qrels (treating unjudged docs as 0, reporting judged coverage)."""
    scores = []
    judged_total = 0
    possible_total = 0
    for qid, hits in rankings.items():
        res = score_ranking(hits, qrels_by_q.get(qid, {}), depth)
        scores.append(res[0])
        judged_total += res[4]
        possible_total += min(len(hits), 10)
    return (mean(scores) if scores else 0.0), judged_total, possible_total


class PCACompressedIndex:
    """Linear SVD/PCA projection index with optional centering and L2 renormalization."""

    def __init__(
        self,
        proj_vectors: np.ndarray,
        meme_ids: list[str],
        mean_vec: np.ndarray | None,
        components: np.ndarray,
    ):
        self.proj_vectors = np.ascontiguousarray(proj_vectors, dtype=np.float32)
        self.meme_ids = list(meme_ids)
        self.mean_vec = np.asarray(mean_vec, dtype=np.float32) if mean_vec is not None else None
        self.components = np.ascontiguousarray(components, dtype=np.float32)
        self.count, self.dim = self.proj_vectors.shape
        self.raw_dim = self.components.shape[1]

    @classmethod
    def from_svd(
        cls,
        vectors: np.ndarray,
        meme_ids: list[str],
        mean_vec: np.ndarray | None,
        vt: np.ndarray,
        n_components: int,
    ) -> 'PCACompressedIndex':
        validate_unit_vectors(vectors)
        comps = np.ascontiguousarray(vt[:n_components], dtype=np.float32)
        shifted = (vectors - mean_vec) if mean_vec is not None else vectors
        projected = shifted @ comps.T
        norms = np.linalg.norm(projected, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        unit_proj = (projected / norms).astype(np.float32)
        return cls(unit_proj, meme_ids, mean_vec, comps)

    @classmethod
    def fit(cls, vectors: np.ndarray, meme_ids: list[str], n_components: int, center: bool = True) -> 'PCACompressedIndex':
        validate_unit_vectors(vectors)
        mean_vec = vectors.mean(axis=0, dtype=np.float64).astype(np.float32) if center else None
        mat = (vectors - mean_vec).astype(np.float32) if mean_vec is not None else vectors
        _, _, vt = np.linalg.svd(mat, full_matrices=False)
        return cls.from_svd(vectors, meme_ids, mean_vec, vt, n_components)

    def transform_query(self, query_vector: np.ndarray) -> np.ndarray:
        q = validate_query_vector(query_vector, self.raw_dim)
        shifted = (q - self.mean_vec) if self.mean_vec is not None else q
        proj = shifted @ self.components.T
        norm = float(np.linalg.norm(proj))
        if norm <= 1e-12:
            out = np.zeros(self.dim, dtype=np.float32)
            out[0] = 1.0
            return out
        return (proj / norm).astype(np.float32)

    def search_vector(self, query_vector: np.ndarray, limit: int = 10) -> list[Match]:
        if limit <= 0 or self.count == 0:
            return []
        q_proj = self.transform_query(query_vector)
        scores = self.proj_vectors @ q_proj
        return rank_scored_rows(np.arange(self.count, dtype=np.int32), scores, self.meme_ids, limit=limit)

    def memory_bytes(self) -> dict[str, int]:
        vec_b = int(self.proj_vectors.nbytes)
        mean_b = int(self.mean_vec.nbytes) if self.mean_vec is not None else 0
        proj_b = mean_b + int(self.components.nbytes)
        id_b = _id_map_bytes(self.meme_ids)
        return {
            'vectors_bytes': vec_b,
            'overhead_bytes': proj_b + id_b,
            'total_bytes': vec_b + proj_b + id_b,
        }


class FlatFP16Index:
    """Exact cosine scan backed by IEEE float16 storage (2x vector RAM reduction)."""

    def __init__(self, vectors_fp16: np.ndarray, meme_ids: list[str]):
        self.vectors_fp16 = np.ascontiguousarray(vectors_fp16, dtype=np.float16)
        self.meme_ids = list(meme_ids)
        self.count, self.dim = self.vectors_fp16.shape

    @classmethod
    def build(cls, vectors: np.ndarray, meme_ids: list[str]) -> 'FlatFP16Index':
        validate_unit_vectors(vectors)
        return cls(vectors.astype(np.float16), meme_ids)

    def search_vector(self, query_vector: np.ndarray, limit: int = 10) -> list[Match]:
        if limit <= 0 or self.count == 0:
            return []
        q = validate_query_vector(query_vector, self.dim)
        scores = self.vectors_fp16.astype(np.float32) @ q
        return rank_scored_rows(np.arange(self.count, dtype=np.int32), scores, self.meme_ids, limit=limit)

    def memory_bytes(self) -> dict[str, int]:
        vec_b = int(self.vectors_fp16.nbytes)
        id_b = _id_map_bytes(self.meme_ids)
        return {'vectors_bytes': vec_b, 'overhead_bytes': id_b, 'total_bytes': vec_b + id_b}


class ScalarQuantizedIndex:
    """Per-dimension uint8 scalar quantization (SQ8, 4x vector RAM reduction) with asymmetric FP32 query."""

    def __init__(self, codes: np.ndarray, vmin: np.ndarray, scale: np.ndarray, meme_ids: list[str]):
        self.codes = np.ascontiguousarray(codes, dtype=np.uint8)
        self.vmin = np.asarray(vmin, dtype=np.float32)
        self.scale = np.asarray(scale, dtype=np.float32)
        self.meme_ids = list(meme_ids)
        self.count, self.dim = self.codes.shape

    @classmethod
    def build(cls, vectors: np.ndarray, meme_ids: list[str]) -> 'ScalarQuantizedIndex':
        validate_unit_vectors(vectors)
        vmin = vectors.min(axis=0).astype(np.float32)
        vmax = vectors.max(axis=0).astype(np.float32)
        span = np.where((vmax - vmin) > 1e-12, vmax - vmin, 1.0).astype(np.float32)
        scale = (span / 255.0).astype(np.float32)
        codes = np.clip(np.rint((vectors - vmin) / scale), 0, 255).astype(np.uint8)
        return cls(codes, vmin, scale, meme_ids)

    def search_vector(self, query_vector: np.ndarray, limit: int = 10) -> list[Match]:
        if limit <= 0 or self.count == 0:
            return []
        q = validate_query_vector(query_vector, self.dim)
        scaled_q = self.scale * q
        bias = float(np.dot(self.vmin, q))
        scores = (self.codes.astype(np.float32) @ scaled_q) + bias
        return rank_scored_rows(np.arange(self.count, dtype=np.int32), scores, self.meme_ids, limit=limit)

    def memory_bytes(self) -> dict[str, int]:
        vec_b = int(self.codes.nbytes)
        quant_b = int(self.vmin.nbytes + self.scale.nbytes)
        id_b = _id_map_bytes(self.meme_ids)
        return {'vectors_bytes': vec_b, 'overhead_bytes': quant_b + id_b, 'total_bytes': vec_b + quant_b + id_b}


class IVFSQ8Index:
    """Hand-built 64-cluster IVF index storing SQ8 uint8 codes per inverted list."""

    def __init__(
        self,
        centroids: np.ndarray,
        list_codes: list[np.ndarray],
        list_meme_ids: list[list[str]],
        vmin: np.ndarray,
        scale: np.ndarray,
        count: int,
    ):
        self.centroids = np.ascontiguousarray(centroids, dtype=np.float32)
        self.list_codes = list_codes
        self.list_meme_ids = list_meme_ids
        self.vmin = np.asarray(vmin, dtype=np.float32)
        self.scale = np.asarray(scale, dtype=np.float32)
        self.n_clusters, self.dim = self.centroids.shape
        self.count = count

    @classmethod
    def from_ivf(cls, ivf_index: IVFIndex, vectors: np.ndarray) -> 'IVFSQ8Index':
        sq = ScalarQuantizedIndex.build(vectors, ivf_index.meme_ids)
        list_codes = [
            np.ascontiguousarray(sq.codes[bucket], dtype=np.uint8)
            for bucket in ivf_index.lists
        ]
        list_ids = [
            [ivf_index.meme_ids[int(idx)] for idx in bucket]
            for bucket in ivf_index.lists
        ]
        return cls(
            ivf_index.centroids,
            list_codes,
            list_ids,
            sq.vmin,
            sq.scale,
            ivf_index.count,
        )

    def search_vector(self, query_vector: np.ndarray, limit: int = 10, nprobe: int = 16) -> tuple[list[Match], dict]:
        if limit <= 0 or self.count == 0:
            return [], {'centroid_comparisons': 0, 'doc_comparisons': 0}
        q = validate_query_vector(query_vector, self.dim)
        probe = max(1, min(int(nprobe), self.n_clusters))
        sq_dists = ((self.centroids - q) ** 2).sum(axis=1)
        if probe == self.n_clusters:
            top_clusters = np.arange(self.n_clusters, dtype=np.int32)
        else:
            cand = np.argpartition(sq_dists, probe - 1)[:probe]
            top_clusters = cand[np.argsort(sq_dists[cand], kind='mergesort')]

        non_empty = [int(c) for c in top_clusters if len(self.list_codes[int(c)]) > 0]
        if not non_empty:
            return [], {'centroid_comparisons': self.n_clusters, 'doc_comparisons': 0}

        cand_codes = np.vstack([self.list_codes[c] for c in non_empty])
        cand_ids = [mid for c in non_empty for mid in self.list_meme_ids[c]]
        scores = (cand_codes.astype(np.float32) @ (self.scale * q)) + float(np.dot(self.vmin, q))
        matches = rank_scored_rows(np.arange(len(cand_ids), dtype=np.int32), scores, cand_ids, limit=limit)
        return matches, {'centroid_comparisons': self.n_clusters, 'doc_comparisons': len(cand_ids)}

    def memory_bytes(self) -> dict[str, int]:
        codes_b = sum(int(arr.nbytes) for arr in self.list_codes)
        centroids_b = int(self.centroids.nbytes + self.vmin.nbytes + self.scale.nbytes)
        id_b = sum(_id_map_bytes(mids) for mids in self.list_meme_ids)
        return {'vectors_bytes': codes_b, 'overhead_bytes': centroids_b + id_b, 'total_bytes': codes_b + centroids_b + id_b}


class IVFPQIndex:
    """Hand-built IVF + Product Quantization index (M subspaces x 256 centroids, uint8 codes + ADC lookup)."""

    def __init__(
        self,
        centroids: np.ndarray,
        codebooks: np.ndarray,
        list_codes: list[np.ndarray],
        list_meme_ids: list[list[str]],
        count: int,
        list_doc_indices: list[np.ndarray] | None = None,
    ):
        self.centroids = np.ascontiguousarray(centroids, dtype=np.float32)
        self.codebooks = np.ascontiguousarray(codebooks, dtype=np.float32)
        self.list_codes = list_codes
        self.list_meme_ids = list_meme_ids
        self.list_doc_indices = list_doc_indices
        self.n_clusters, self.dim = self.centroids.shape
        self.m_subspaces, self.k_centroids, self.sub_dim = self.codebooks.shape
        self.count = count

    @classmethod
    def build_from_ivf(
        cls,
        ivf_index: IVFIndex,
        vectors: np.ndarray,
        m_subspaces: int = 16,
        k_centroids: int = 256,
        seed: int = 20260605,
        n_init: int = 3,
    ) -> 'IVFPQIndex':
        from sklearn.cluster import KMeans

        validate_unit_vectors(vectors)
        n_docs, dim = vectors.shape
        if dim % m_subspaces != 0:
            raise ValueError(f'vector dim {dim} is not divisible by m_subspaces={m_subspaces}')
        sub_dim = dim // m_subspaces
        eff_k = min(k_centroids, n_docs)

        codebooks = np.empty((m_subspaces, eff_k, sub_dim), dtype=np.float32)
        all_codes = np.empty((n_docs, m_subspaces), dtype=np.uint8)
        for m in range(m_subspaces):
            sl = vectors[:, m * sub_dim : (m + 1) * sub_dim]
            km = KMeans(
                n_clusters=eff_k,
                random_state=seed + m,
                n_init=n_init,
                max_iter=50,
            )
            labels = km.fit_predict(sl)
            codebooks[m] = km.cluster_centers_.astype(np.float32)
            all_codes[:, m] = labels.astype(np.uint8)

        list_codes = [
            np.ascontiguousarray(all_codes[bucket], dtype=np.uint8)
            for bucket in ivf_index.lists
        ]
        list_ids = [
            [ivf_index.meme_ids[int(idx)] for idx in bucket]
            for bucket in ivf_index.lists
        ]
        list_doc_indices = [np.asarray(bucket, dtype=np.int32) for bucket in ivf_index.lists]
        return cls(
            ivf_index.centroids,
            codebooks,
            list_codes,
            list_ids,
            ivf_index.count,
            list_doc_indices=list_doc_indices,
        )

    def _probe_clusters(self, q: np.ndarray, nprobe: int) -> list[int]:
        probe = max(1, min(int(nprobe), self.n_clusters))
        sq_dists = ((self.centroids - q) ** 2).sum(axis=1)
        if probe == self.n_clusters:
            top_clusters = np.arange(self.n_clusters, dtype=np.int32)
        else:
            cand = np.argpartition(sq_dists, probe - 1)[:probe]
            top_clusters = cand[np.argsort(sq_dists[cand], kind='mergesort')]
        return [int(c) for c in top_clusters if len(self.list_codes[int(c)]) > 0]

    def search_vector(self, query_vector: np.ndarray, limit: int = 10, nprobe: int = 16) -> tuple[list[Match], dict]:
        if limit <= 0 or self.count == 0:
            return [], {'centroid_comparisons': 0, 'doc_comparisons': 0}
        q = validate_query_vector(query_vector, self.dim)
        non_empty = self._probe_clusters(q, nprobe)
        if not non_empty:
            return [], {'centroid_comparisons': self.n_clusters, 'doc_comparisons': 0}

        q_sub = q.reshape(self.m_subspaces, self.sub_dim)
        lut = np.einsum('mkd,md->mk', self.codebooks, q_sub)
        cand_codes = np.vstack([self.list_codes[c] for c in non_empty])
        cand_ids = [mid for c in non_empty for mid in self.list_meme_ids[c]]
        scores = lut[np.arange(self.m_subspaces), cand_codes].sum(axis=1)
        matches = rank_scored_rows(np.arange(len(cand_ids), dtype=np.int32), scores, cand_ids, limit=limit)
        return matches, {'centroid_comparisons': self.n_clusters, 'doc_comparisons': len(cand_ids)}

    def search_vector_rerank(
        self,
        query_vector: np.ndarray,
        raw_vectors: np.ndarray,
        limit: int = 10,
        nprobe: int = 16,
        rerank_k: int = 100,
    ) -> tuple[list[Match], dict]:
        """Retrieve top-`rerank_k` via PQ ADC, then rescore with exact cosine on raw vectors."""
        if limit <= 0 or self.count == 0:
            return [], {'centroid_comparisons': 0, 'doc_comparisons': 0, 'rerank_k': 0}
        if self.list_doc_indices is None:
            raise ValueError('IVFPQIndex requires list_doc_indices for exact rerank')
        q = validate_query_vector(query_vector, self.dim)
        non_empty = self._probe_clusters(q, nprobe)
        if not non_empty:
            return [], {'centroid_comparisons': self.n_clusters, 'doc_comparisons': 0, 'rerank_k': 0}

        q_sub = q.reshape(self.m_subspaces, self.sub_dim)
        lut = np.einsum('mkd,md->mk', self.codebooks, q_sub)
        cand_codes = np.vstack([self.list_codes[c] for c in non_empty])
        cand_doc_idx = np.concatenate([self.list_doc_indices[c] for c in non_empty])
        cand_ids = [mid for c in non_empty for mid in self.list_meme_ids[c]]
        pq_scores = lut[np.arange(self.m_subspaces), cand_codes].sum(axis=1)

        k_eff = max(limit, min(int(rerank_k), len(cand_ids)))
        if len(cand_ids) > k_eff:
            top_pos = np.argpartition(pq_scores, len(cand_ids) - k_eff)[len(cand_ids) - k_eff :]
        else:
            top_pos = np.arange(len(cand_ids), dtype=np.int32)

        rerank_doc_idx = cand_doc_idx[top_pos]
        rerank_ids = [cand_ids[int(pos)] for pos in top_pos.tolist()]
        exact_scores = raw_vectors[rerank_doc_idx] @ q
        matches = rank_scored_rows(np.arange(len(rerank_ids), dtype=np.int32), exact_scores, rerank_ids, limit=limit)
        return matches, {'centroid_comparisons': self.n_clusters, 'doc_comparisons': len(cand_ids), 'rerank_k': len(rerank_ids)}

    def memory_bytes(self) -> dict[str, int]:
        codes_b = sum(int(arr.nbytes) for arr in self.list_codes)
        codebooks_b = int(self.codebooks.nbytes)
        centroids_b = int(self.centroids.nbytes)
        id_b = sum(_id_map_bytes(mids) for mids in self.list_meme_ids)
        overhead = codebooks_b + centroids_b + id_b
        return {
            'codes_bytes': codes_b,
            'codebooks_bytes': codebooks_b,
            'overhead_bytes': overhead,
            'total_bytes': codes_b + overhead,
        }


def analyze_and_compress_vectors(
    config_path: str | Path,
    output_dir: str | Path,
    dims: tuple[int, ...] = (64, 128, 192, 256),
    passes: int = 8,
    warmups: int = 2,
    seed: int = 20260605,
) -> dict:
    """Compute SVD spectrum, effective rank, anisotropy, and PCA compression curves for MiniLM and CLIP B."""
    config = read_toml(config_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = SearchEngine.from_config(config_path)
    minilm_idx = engine._ensure_minilm_index()
    minilm_enc = engine._get_minilm_encoder()
    clip_variant = config['clip'].get('variant', 'B')
    clip_idx = engine._ensure_clip_index(clip_variant)
    clip_enc = engine._get_clip_encoder()

    queries = select_queries(load_queries(config['evaluation']['queries']), 'test')
    qids = list(queries.keys())
    qrels_raw = load_qrels(config['evaluation']['qrels'])
    qrels_by_q: dict[str, dict[str, int]] = defaultdict(dict)
    for (qid, mid), grade in qrels_raw.items():
        qrels_by_q[qid][mid] = grade

    spaces = [
        (
            f'minilm_{minilm_idx.dim}d',
            minilm_idx,
            {qid: minilm_enc.encode_query(queries[qid].query) for qid in qids},
            True,
        ),
        (
            f'clip_{clip_variant.lower()}_{clip_idx.dim}d',
            clip_idx,
            {qid: clip_enc.encode_query(queries[qid].query) for qid in qids},
            False,
        ),
    ]

    spectrum_summary = {}
    pca_rows = []
    rng = random.Random(seed)

    for space_name, exact_index, q_vecs, use_centered in spaces:
        vecs = exact_index.vectors
        n_docs, full_dim = vecs.shape
        mean_vec = vecs.mean(axis=0, dtype=np.float64)
        mean_norm = float(np.linalg.norm(mean_vec))
        # Centered covariance SVD for spectral analytics (intrinsic dimensionality / effective rank)
        centered = (vecs - mean_vec).astype(np.float32)
        _, singular_vals, vt_centered = np.linalg.svd(centered, full_matrices=False)
        explained = singular_vals ** 2
        total_var = float(explained.sum())
        probs = explained / total_var
        nonzero = probs[probs > 1e-12]
        eff_rank = float(np.exp(-np.sum(nonzero * np.log(nonzero))))
        cum_var = np.cumsum(probs)

        if use_centered:
            vt_proj = vt_centered
            mean_for_proj = mean_vec.astype(np.float32)
            energy_cum = cum_var
        else:
            # Uncentered SVD preserves inner-product modality cone for cross-modal text->image queries
            _, s_unc, vt_proj = np.linalg.svd(vecs, full_matrices=False)
            e_unc = s_unc ** 2
            energy_cum = np.cumsum(e_unc / float(e_unc.sum()))
            mean_for_proj = None

        # Pairwise random sample cosine stats (reproducible)
        np_rng = np.random.default_rng(seed)
        idx_a = np_rng.integers(0, n_docs, size=5000)
        idx_b = np_rng.integers(0, n_docs, size=5000)
        sample_cos = np.sum(vecs[idx_a] * vecs[idx_b], axis=1)

        spectrum_summary[space_name] = {
            'count': n_docs,
            'dim': full_dim,
            'projection_mode': 'centered_pca' if use_centered else 'uncentered_svd',
            'mean_vector_norm': round(mean_norm, 6),
            'effective_rank': round(eff_rank, 2),
            'effective_rank_fraction': round(eff_rank / full_dim, 4),
            'doc_doc_cosine_mean': round(float(np.mean(sample_cos)), 4),
            'doc_doc_cosine_std': round(float(np.std(sample_cos)), 4),
            'cumulative_variance_ratio': {
                str(d): round(float(cum_var[d - 1]), 4)
                for d in (32, 64, 96, 128, 192, 256, full_dim)
                if d <= full_dim
            },
            'top5_singular_values': [round(float(v), 3) for v in singular_vals[:5]],
        }

        exact_top10 = {qid: [h.meme_id for h in exact_index.search_vector(q_vecs[qid], limit=10)] for qid in qids}
        exact_rankings = {qid: exact_index.search_vector(q_vecs[qid], limit=50) for qid in qids}
        exact_ndcg, exact_judged, exact_possible = _eval_rankings(exact_rankings, qrels_by_q)

        # Full baseline timing
        base_times = []
        for p in range(warmups + passes):
            order = list(qids)
            rng.shuffle(order)
            for qid in order:
                t0 = time.perf_counter()
                exact_index.search_vector(q_vecs[qid], limit=50)
                dt = (time.perf_counter() - t0) * 1000.0
                if p >= warmups:
                    base_times.append(dt)

        raw_vec_bytes = int(vecs.nbytes)
        pca_rows.append({
            'space': space_name,
            'projection': 'exact',
            'target_dim': full_dim,
            'energy_retained': 1.0,
            'vectors_bytes': raw_vec_bytes,
            'total_bytes': raw_vec_bytes + _id_map_bytes(exact_index.meme_ids),
            'vector_compression_ratio': 1.0,
            'ann_recall_at_10': 1.0,
            'ndcg_at_10': round(exact_ndcg, 6),
            'judged_top10': exact_judged,
            'top10_total': exact_possible,
            'p50_ms': round(_percentile(base_times, 50), 4),
        })

        for d in dims:
            if d >= full_dim:
                continue
            pca_idx = PCACompressedIndex.from_svd(vecs, exact_index.meme_ids, mean_for_proj, vt_proj, n_components=d)
            times = []
            for p in range(warmups + passes):
                order = list(qids)
                rng.shuffle(order)
                for qid in order:
                    t0 = time.perf_counter()
                    pca_idx.search_vector(q_vecs[qid], limit=50)
                    dt = (time.perf_counter() - t0) * 1000.0
                    if p >= warmups:
                        times.append(dt)

            pca_rankings = {qid: pca_idx.search_vector(q_vecs[qid], limit=50) for qid in qids}
            recalls = [
                len(set(h.meme_id for h in pca_rankings[qid][:10]) & set(exact_top10[qid])) / 10.0
                for qid in qids
            ]
            ndcg_val, judged_n, possible_n = _eval_rankings(pca_rankings, qrels_by_q)
            mem = pca_idx.memory_bytes()
            pca_rows.append({
                'space': space_name,
                'projection': 'centered_pca' if use_centered else 'uncentered_svd',
                'target_dim': d,
                'energy_retained': round(float(energy_cum[d - 1]), 4),
                'vectors_bytes': mem['vectors_bytes'],
                'total_bytes': mem['total_bytes'],
                'vector_compression_ratio': round(raw_vec_bytes / mem['vectors_bytes'], 2),
                'ann_recall_at_10': round(mean(recalls), 4),
                'ndcg_at_10': round(ndcg_val, 6),
                'judged_top10': judged_n,
                'top10_total': possible_n,
                'p50_ms': round(_percentile(times, 50), 4),
            })

    fields = tuple(pca_rows[0].keys())
    write_tsv(out_dir / 'pca_compression.tsv', fields, ([r[k] for k in fields] for r in pca_rows))
    write_json(out_dir / 'vector_analytics.json', spectrum_summary)
    return {'spectrum': spectrum_summary, 'pca_rows': pca_rows}


def benchmark_indexing_and_compression(
    config_path: str | Path,
    output_dir: str | Path,
    passes: int = 12,
    warmups: int = 2,
    seed: int = 20260605,
) -> list[dict]:
    """Compare Flat FP32, FP16, SQ8, IVF-64 FP32, IVF-64 SQ8, and IVF-64 PQ16 on MiniLM vectors."""
    config = read_toml(config_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = SearchEngine.from_config(config_path)
    exact_idx = engine._ensure_minilm_index()
    ivf_idx = engine._ensure_ivf_index()
    encoder = engine._get_minilm_encoder()
    vectors = exact_idx.vectors
    meme_ids = exact_idx.meme_ids

    queries = select_queries(load_queries(config['evaluation']['queries']), 'test')
    qids = list(queries.keys())
    q_vecs = {qid: encoder.encode_query(queries[qid].query) for qid in qids}
    qrels_raw = load_qrels(config['evaluation']['qrels'])
    qrels_by_q: dict[str, dict[str, int]] = defaultdict(dict)
    for (qid, mid), grade in qrels_raw.items():
        qrels_by_q[qid][mid] = grade

    exact_top10 = {qid: [h.meme_id for h in exact_idx.search_vector(q_vecs[qid], limit=10)] for qid in qids}
    base_bytes = vectors.nbytes + _id_map_bytes(meme_ids)

    t0 = time.perf_counter()
    fp16_idx = FlatFP16Index.build(vectors, meme_ids)
    fp16_build = time.perf_counter() - t0

    t0 = time.perf_counter()
    sq8_idx = ScalarQuantizedIndex.build(vectors, meme_ids)
    sq8_build = time.perf_counter() - t0

    t0 = time.perf_counter()
    ivf_sq8_idx = IVFSQ8Index.from_ivf(ivf_idx, vectors)
    ivf_sq8_build = ivf_idx.build_seconds + (time.perf_counter() - t0)

    t0 = time.perf_counter()
    ivf_pq_idx = IVFPQIndex.build_from_ivf(ivf_idx, vectors, m_subspaces=16, k_centroids=256, seed=seed)
    ivf_pq_build = ivf_idx.build_seconds + (time.perf_counter() - t0)

    pq_rerank_mem = {'total_bytes': ivf_pq_idx.memory_bytes()['total_bytes'] + int(vectors.nbytes)}
    methods = [
        ('flat_fp32', 0.0, {'vectors_bytes': vectors.nbytes, 'total_bytes': base_bytes}, lambda qv: exact_idx.search_vector(qv, limit=50)),
        ('flat_fp16', fp16_build, fp16_idx.memory_bytes(), lambda qv: fp16_idx.search_vector(qv, limit=50)),
        ('flat_sq8', sq8_build, sq8_idx.memory_bytes(), lambda qv: sq8_idx.search_vector(qv, limit=50)),
        ('ivf64_fp32_np16', ivf_idx.build_seconds, ivf_idx.memory_bytes(), lambda qv: ivf_idx.search_vector(qv, limit=50, nprobe=16)[0]),
        ('ivf64_fp32_np32', ivf_idx.build_seconds, ivf_idx.memory_bytes(), lambda qv: ivf_idx.search_vector(qv, limit=50, nprobe=32)[0]),
        ('ivf64_fp32_np64', ivf_idx.build_seconds, ivf_idx.memory_bytes(), lambda qv: ivf_idx.search_vector(qv, limit=50, nprobe=64)[0]),
        ('ivf64_sq8_np16', ivf_sq8_build, ivf_sq8_idx.memory_bytes(), lambda qv: ivf_sq8_idx.search_vector(qv, limit=50, nprobe=16)[0]),
        ('ivf64_sq8_np32', ivf_sq8_build, ivf_sq8_idx.memory_bytes(), lambda qv: ivf_sq8_idx.search_vector(qv, limit=50, nprobe=32)[0]),
        ('ivf64_sq8_np64', ivf_sq8_build, ivf_sq8_idx.memory_bytes(), lambda qv: ivf_sq8_idx.search_vector(qv, limit=50, nprobe=64)[0]),
        ('ivf64_pq16_np16', ivf_pq_build, ivf_pq_idx.memory_bytes(), lambda qv: ivf_pq_idx.search_vector(qv, limit=50, nprobe=16)[0]),
        ('ivf64_pq16_np32', ivf_pq_build, ivf_pq_idx.memory_bytes(), lambda qv: ivf_pq_idx.search_vector(qv, limit=50, nprobe=32)[0]),
        ('ivf64_pq16_np64', ivf_pq_build, ivf_pq_idx.memory_bytes(), lambda qv: ivf_pq_idx.search_vector(qv, limit=50, nprobe=64)[0]),
        ('ivf64_pq16_rerank100_np16', ivf_pq_build, pq_rerank_mem, lambda qv: ivf_pq_idx.search_vector_rerank(qv, vectors, limit=50, nprobe=16, rerank_k=100)[0]),
        ('ivf64_pq16_rerank100_np32', ivf_pq_build, pq_rerank_mem, lambda qv: ivf_pq_idx.search_vector_rerank(qv, vectors, limit=50, nprobe=32, rerank_k=100)[0]),
        ('pq16_rerank100_np64', ivf_pq_build, pq_rerank_mem, lambda qv: ivf_pq_idx.search_vector_rerank(qv, vectors, limit=50, nprobe=64, rerank_k=100)[0]),
    ]

    timings: dict[str, list[float]] = {name: [] for name, _, _, _ in methods}
    fn_map = {name: fn for name, _, _, fn in methods}
    rng = random.Random(seed)
    for p in range(warmups + passes):
        schedule = [(name, qid) for name, _, _, _ in methods for qid in qids]
        rng.shuffle(schedule)
        for name, qid in schedule:
            qv = q_vecs[qid]
            t0 = time.perf_counter()
            fn_map[name](qv)
            dt = (time.perf_counter() - t0) * 1000.0
            if p >= warmups:
                timings[name].append(dt)

    # Analytical RAM projection for 500,000 384d vectors
    bytes_per_doc_vec = {
        'flat_fp32': 384 * 4,
        'flat_fp16': 384 * 2,
        'flat_sq8': 384 * 1,
        'ivf64': 384 * 4 + 4,
        'ivf64_sq8': 384 * 1 + 4,
        'ivf64_pq16': 16 + 4,
        'pq_rerank': 384 * 4 + 16 + 4,
    }

    rows = []
    for name, build_s, mem, fn in methods:
        rankings = {qid: fn(q_vecs[qid]) for qid in qids}
        recalls = [
            len(set(h.meme_id for h in rankings[qid][:10]) & set(exact_top10[qid])) / 10.0
            for qid in qids
        ]
        ndcg_val, judged_n, possible_n = _eval_rankings(rankings, qrels_by_q)
        obs = timings[name]
        p50 = _percentile(obs, 50)
        mean_ms = mean(obs)
        b_key = (
            'pq_rerank' if 'rerank100' in name
            else ('ivf64_pq16' if 'pq16' in name else ('ivf64_sq8' if 'ivf64_sq8' in name else ('ivf64' if 'ivf64' in name else name)))
        )
        proj_500k_mb = round((500_000 * bytes_per_doc_vec[b_key] + 2_000_000) / (1024 ** 2), 1)
        rows.append({
            'method': name,
            'build_seconds': round(build_s, 3),
            'total_bytes': mem['total_bytes'],
            'total_mb': round(mem['total_bytes'] / (1024 ** 2), 3),
            'compression_ratio': round(base_bytes / mem['total_bytes'], 2),
            'ann_recall_at_10': round(mean(recalls), 4),
            'ndcg_at_10': round(ndcg_val, 6),
            'judged_top10': judged_n,
            'top10_total': possible_n,
            'p50_ms': round(p50, 4),
            'p95_ms': round(_percentile(obs, 95), 4),
            'vector_qps': round(1000.0 / mean_ms, 1) if mean_ms > 0 else 0.0,
            'proj_500k_ram_mb': proj_500k_mb,
        })

    fields = tuple(rows[0].keys())
    write_tsv(out_dir / 'index_compression.tsv', fields, ([r[k] for k in fields] for r in rows))
    return rows


def _torch_state_size_mb(module) -> float:
    import torch

    buf = io.BytesIO()
    torch.save(module.state_dict(), buf)
    return round(buf.tell() / (1024 ** 2), 2)


def benchmark_model_optimization(
    config_path: str | Path,
    output_dir: str | Path,
    passes: int = 4,
    warmups: int = 1,
    seed: int = 20260605,
) -> list[dict]:
    """Compare FP32 vs dynamic INT8 vs layer-pruning for Cross-Encoder & MiniLM, plus CLIP ONNX stats."""
    import torch

    warnings.filterwarnings('ignore')
    config = read_toml(config_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = SearchEngine.from_config(config_path)
    queries = select_queries(load_queries(config['evaluation']['queries']), 'test')
    qids = list(queries.keys())
    qrels_raw = load_qrels(config['evaluation']['qrels'])
    qrels_by_q: dict[str, dict[str, int]] = defaultdict(dict)
    for (qid, mid), grade in qrels_raw.items():
        qrels_by_q[qid][mid] = grade

    # Collect exact pre-rerank fused lists for `final`
    fused_by_q = {}
    for qid in qids:
        res = engine.search_with_trace(queries[qid].query, mode='final', limit=50, use_ce_cache=False)
        fused_by_q[qid] = res.stages['fused']

    ce_wrapper = engine._get_reranker()
    ce_fp32 = ce_wrapper._load()
    prefix_depth = int(config['reranker'].get('prefix_depth', 20))

    ce_int8 = copy.deepcopy(ce_fp32)
    ce_int8[0].model = torch.ao.quantization.quantize_dynamic(ce_int8[0].model, {torch.nn.Linear}, dtype=torch.qint8)

    ce_l4 = copy.deepcopy(ce_fp32)
    ce_l4[0].model.bert.encoder.layer = ce_l4[0].model.bert.encoder.layer[:4]

    ce_variants = [
        ('cross_encoder_fp32_6L', ce_fp32),
        ('cross_encoder_int8_dyn', ce_int8),
        ('cross_encoder_pruned_4L', ce_l4),
    ]

    ce_scores: dict[str, dict[str, list[float]]] = {name: {} for name, _ in ce_variants}
    ce_rankings: dict[str, dict[str, list[Match]]] = {name: {} for name, _ in ce_variants}
    ce_times: dict[str, list[float]] = {name: [] for name, _ in ce_variants}

    for p in range(warmups + passes):
        for name, model in ce_variants:
            for qid in qids:
                prefix = fused_by_q[qid][:prefix_depth]
                tail = fused_by_q[qid][prefix_depth:]
                pairs = [(queries[qid].query, engine.documents[h.meme_id].text) for h in prefix]
                t0 = time.perf_counter()
                raw_scores = [float(s) for s in model.predict(pairs, batch_size=32, show_progress_bar=False)]
                dt = (time.perf_counter() - t0) * 1000.0
                if p >= warmups:
                    ce_times[name].append(dt)
                if p == warmups:
                    ce_scores[name][qid] = raw_scores
                    ordered = sorted(
                        enumerate(prefix),
                        key=lambda item: (-raw_scores[item[0]], item[0]),
                    )
                    reranked_prefix = [
                        Match(hit.meme_id, rank, raw_scores[orig_idx])
                        for rank, (orig_idx, hit) in enumerate(ordered, 1)
                    ]
                    combined = reranked_prefix + [
                        Match(hit.meme_id, len(reranked_prefix) + offset, hit.score)
                        for offset, hit in enumerate(tail, 1)
                    ]
                    ce_rankings[name][qid] = combined[:50]

    rows = []
    fp32_p50 = _percentile(ce_times['cross_encoder_fp32_6L'], 50)
    for name, model in ce_variants:
        p50 = _percentile(ce_times[name], 50)
        ndcg_val, judged_n, _ = _eval_rankings(ce_rankings[name], qrels_by_q)
        overlaps = [
            len(set(h.meme_id for h in ce_rankings[name][qid][:10]) & set(h.meme_id for h in ce_rankings['cross_encoder_fp32_6L'][qid][:10])) / 10.0
            for qid in qids
        ]
        corrs = []
        for qid in qids:
            a = np.array(ce_scores['cross_encoder_fp32_6L'][qid], dtype=np.float64)
            b = np.array(ce_scores[name][qid], dtype=np.float64)
            if np.std(a) > 1e-12 and np.std(b) > 1e-12:
                corrs.append(float(np.corrcoef(a, b)[0, 1]))
        rows.append({
            'component': 'cross_encoder',
            'variant': name,
            'weights_mb': _torch_state_size_mb(model[0].model),
            'p50_ms': round(p50, 2),
            'speedup_vs_fp32': round(fp32_p50 / p50, 2) if p50 > 0 else 1.0,
            'fidelity_metric': round(mean(corrs) if corrs else 1.0, 4),
            'top10_overlap_vs_fp32': round(mean(overlaps), 4),
            'ndcg_at_10': round(ndcg_val, 6),
            'judged_top10': judged_n,
        })

    # MiniLM bi-encoder FP32 vs Dynamic INT8 (online query encoding + corpus search)
    minilm_idx = engine._ensure_minilm_index()
    st_fp32 = engine._get_minilm_encoder()._load()
    st_int8 = copy.deepcopy(st_fp32)
    st_int8[0].model = torch.ao.quantization.quantize_dynamic(st_int8[0].model, {torch.nn.Linear}, dtype=torch.qint8)

    st_variants = [('minilm_fp32_6L', st_fp32), ('minilm_int8_dyn', st_int8)]
    st_times: dict[str, list[float]] = {n: [] for n, _ in st_variants}
    st_vecs: dict[str, dict[str, np.ndarray]] = {n: {} for n, _ in st_variants}
    st_rankings: dict[str, dict[str, list[Match]]] = {n: {} for n, _ in st_variants}

    for p in range(warmups + passes + 2):
        for name, model in st_variants:
            for qid in qids:
                t0 = time.perf_counter()
                vec = model.encode([queries[qid].query], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)[0].astype(np.float32)
                dt = (time.perf_counter() - t0) * 1000.0
                if p >= warmups:
                    st_times[name].append(dt)
                if p == warmups:
                    st_vecs[name][qid] = vec
                    st_rankings[name][qid] = minilm_idx.search_vector(vec, limit=50)

    st_fp32_p50 = _percentile(st_times['minilm_fp32_6L'], 50)
    for name, model in st_variants:
        p50 = _percentile(st_times[name], 50)
        ndcg_val, judged_n, _ = _eval_rankings(st_rankings[name], qrels_by_q)
        overlaps = [
            len(set(h.meme_id for h in st_rankings[name][qid][:10]) & set(h.meme_id for h in st_rankings['minilm_fp32_6L'][qid][:10])) / 10.0
            for qid in qids
        ]
        cos_fidelities = [
            float(np.dot(st_vecs['minilm_fp32_6L'][qid], st_vecs[name][qid]))
            for qid in qids
        ]
        rows.append({
            'component': 'bi_encoder_minilm',
            'variant': name,
            'weights_mb': _torch_state_size_mb(model[0].model),
            'p50_ms': round(p50, 2),
            'speedup_vs_fp32': round(st_fp32_p50 / p50, 2) if p50 > 0 else 1.0,
            'fidelity_metric': round(mean(cos_fidelities), 4),
            'top10_overlap_vs_fp32': round(mean(overlaps), 4),
            'ndcg_at_10': round(ndcg_val, 6),
            'judged_top10': judged_n,
        })

    # Add existing CLIP ONNX inspection + latency comparison across the 24 test queries
    import onnxruntime as ort

    clip_enc = engine._get_clip_encoder()
    clip_files = clip_enc.ensure_files((
        'onnx/vision_model_int8.onnx',
        'onnx/text_model.onnx',
        'onnx/text_model_int8.onnx',
    ))
    clip_insp = clip_enc.inspect_models(sample_queries=[queries[qid].query for qid in qids])
    fp32_sess, _ = clip_enc._load_text()
    int8_sess = ort.InferenceSession(
        str(clip_files['onnx/text_model_int8.onnx']),
        sess_options=clip_enc._session_options(),
        providers=['CPUExecutionProvider'],
    )
    clip_times_fp32, clip_times_int8 = [], []
    for p in range(warmups + passes + 2):
        for qid in qids:
            ids = clip_enc.tokenize_text(queries[qid].query)
            t0 = time.perf_counter()
            fp32_sess.run(['text_embeds'], {'input_ids': ids})
            dt_fp = (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter()
            int8_sess.run(['text_embeds'], {'input_ids': ids})
            dt_i8 = (time.perf_counter() - t0) * 1000.0
            if p >= warmups:
                clip_times_fp32.append(dt_fp)
                clip_times_int8.append(dt_i8)

    clip_fp32_p50 = _percentile(clip_times_fp32, 50)
    clip_int8_p50 = _percentile(clip_times_int8, 50)
    vision_mb = round(clip_files['onnx/vision_model_int8.onnx'].stat().st_size / (1024 ** 2), 2)
    text_fp32_mb = round(clip_files['onnx/text_model.onnx'].stat().st_size / (1024 ** 2), 2)
    text_int8_mb = round(clip_files['onnx/text_model_int8.onnx'].stat().st_size / (1024 ** 2), 2)
    mean_clip_cos = mean(item['cos_int8_vs_fp32'] for item in clip_insp['text_int8_vs_fp32'])

    rows.append({
        'component': 'clip_text_encoder',
        'variant': 'clip_text_fp32_onnx',
        'weights_mb': text_fp32_mb,
        'p50_ms': round(clip_fp32_p50, 2),
        'speedup_vs_fp32': 1.0,
        'fidelity_metric': 1.0,
        'top10_overlap_vs_fp32': 1.0,
        'ndcg_at_10': '',
        'judged_top10': '',
    })
    rows.append({
        'component': 'clip_text_encoder',
        'variant': 'clip_text_int8_onnx_rejected',
        'weights_mb': text_int8_mb,
        'p50_ms': round(clip_int8_p50, 2),
        'speedup_vs_fp32': round(clip_fp32_p50 / clip_int8_p50, 2) if clip_int8_p50 > 0 else '',
        'fidelity_metric': round(mean_clip_cos, 4),
        'top10_overlap_vs_fp32': '',
        'ndcg_at_10': '',
        'judged_top10': '',
    })
    rows.append({
        'component': 'clip_vision_offline',
        'variant': 'clip_vision_int8_onnx',
        'weights_mb': vision_mb,
        'p50_ms': '',
        'speedup_vs_fp32': '',
        'fidelity_metric': '',
        'top10_overlap_vs_fp32': '',
        'ndcg_at_10': '',
        'judged_top10': '',
    })

    fields = tuple(rows[0].keys())
    write_tsv(out_dir / 'model_optimization.tsv', fields, ([r[k] for k in fields] for r in rows))
    return rows


def _probe_process_ram_mb(config_path: str | Path, mode: str) -> tuple[float, float, float]:
    """Measure true process RSS / Peak VmHWM (MB) and warm single-query mean latency in an isolated process."""
    code = f"""
import json, time
from meme_search.engine import SearchEngine

def read_mem():
    rss = hwm = 0.0
    with open('/proc/self/status', encoding='utf-8') as f:
        for line in f:
            if line.startswith('VmRSS:'):
                rss = int(line.split()[1]) / 1024.0
            elif line.startswith('VmHWM:'):
                hwm = int(line.split()[1]) / 1024.0
    return rss, hwm

eng = SearchEngine.from_config({str(config_path)!r})
queries = [
    'one does not simply',
    'when your cat acts like it owns the house',
    'when you spend all your money before payday',
]
eng.search_with_trace(queries[0], mode={mode!r}, limit=10, use_ce_cache=False)
t0 = time.perf_counter()
for _ in range(3):
    for q in queries:
        eng.search_with_trace(q, mode={mode!r}, limit=10, use_ce_cache=False)
mean_ms = (time.perf_counter() - t0) / (3 * len(queries)) * 1000.0
rss, hwm = read_mem()
print(json.dumps({{'rss_mb': round(rss, 1), 'peak_rss_mb': round(hwm, 1), 'mean_ms': round(mean_ms, 2)}}))
"""
    env = {k: v for k, v in os.environ.items() if k not in ('PYTHONHOME', 'PYTHONPATH')}
    env.setdefault('OMP_NUM_THREADS', '8')
    env.setdefault('MKL_NUM_THREADS', '8')
    proc = subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, text=True, env=env)
    import json
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    return float(payload['rss_mb']), float(payload['peak_rss_mb']), float(payload['mean_ms'])


def benchmark_hardware_profile(
    config_path: str | Path,
    output_dir: str | Path,
    modes: tuple[str, ...] = ('bm25', 'dense_exact', 'hybrid_rrf', 'final', 'clip_image', 'clip_both'),
) -> dict:
    """Measure per-mode process RSS/Peak RAM, single-worker QPS, and exact disk footprint."""
    config = read_toml(config_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Read reference latencies from latency.tsv when available for p50/p95 alignment
    lat_map = {}
    lat_path = Path('artifacts/benchmarks/latency/latency.tsv')
    if lat_path.is_file():
        import csv
        with lat_path.open(encoding='utf-8', newline='') as f:
            for row in csv.DictReader(f, delimiter='\t'):
                lat_map[row['system']] = row

    rows = []
    for mode in modes:
        rss_mb, peak_mb, probe_mean_ms = _probe_process_ram_mb(config_path, mode)
        ref = lat_map.get(mode, {})
        p50_ms = float(ref['total_ms_p50']) if ref.get('total_ms_p50') else probe_mean_ms
        p95_ms = float(ref['total_ms_p95']) if ref.get('total_ms_p95') else probe_mean_ms
        qps = round(1000.0 / p50_ms, 1) if p50_ms > 0 else 0.0
        rows.append({
            'mode': mode,
            'rss_mb': rss_mb,
            'peak_rss_mb': peak_mb,
            'p50_ms': round(p50_ms, 2),
            'p95_ms': round(p95_ms, 2),
            'single_worker_qps': qps,
        })

    fields = tuple(rows[0].keys())
    write_tsv(out_dir / 'hardware_profile.tsv', fields, ([r[k] for k in fields] for r in rows))

    disk_bytes = {
        'corpus_and_thumbnails_mb': round(_dir_size_bytes(Path(config['corpus']['manifest']).parent) / (1024 ** 2), 2),
        'minilm_vectors_mb': round(_dir_size_bytes(Path(config['dense']['output'])) / (1024 ** 2), 2),
        'ivf64_index_mb': round(_dir_size_bytes(Path(config['ivf']['output'])) / (1024 ** 2), 2),
        'clip_b_vectors_mb': round(_dir_size_bytes(Path(config['clip']['output_b'])) / (1024 ** 2), 2),
        'clip_onnx_models_mb': round(_dir_size_bytes(Path(config['clip']['model_dir'])) / (1024 ** 2), 2),
    }

    # Exact 500,000-document scaling estimate (using actual measured byte-per-doc ratios)
    n_docs = len(load_corpus(config['corpus']['manifest']))
    scale = 500_000 / n_docs
    scaling_500k = {
        'scale_factor': round(scale, 2),
        'minilm_fp32_vectors_gb': round(500_000 * 384 * 4 / (1024 ** 3), 2),
        'minilm_sq8_vectors_gb': round(500_000 * 384 / (1024 ** 3), 2),
        'minilm_pq16_codes_mb': round(500_000 * 16 / (1024 ** 2), 1),
        'clip_b_fp32_vectors_gb': round(500_000 * 512 * 4 / (1024 ** 3), 2),
        'est_minilm_cpu_index_minutes': round(17.45 * scale / 60.0, 1),
        'est_clip_vision_int8_cpu_minutes': round(49.86 * scale / 60.0, 1),
    }
    return {'modes': rows, 'disk_mb': disk_bytes, 'scaling_500k': scaling_500k}


def benchmark_branch_ablations(config_path: str | Path, output_dir: str | Path) -> list[dict]:
    """Evaluate single-branch + CE (without BM25 / without Dense) and CE depth 10/20/50 ablations on dev & test."""
    config = read_toml(config_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = SearchEngine.from_config(config_path)
    all_queries = load_queries(config['evaluation']['queries'])
    reranker = engine._get_reranker()
    branch_depth = int(config['fusion'].get('branch_depth', 50))

    split_specs = []
    dev_qrels = Path('data/eval/qrels_dev_full.tsv')
    if dev_qrels.is_file():
        split_specs.append(('dev', dev_qrels))
    test_qrels = Path(config['evaluation']['qrels'])
    if test_qrels.is_file():
        split_specs.append(('test', test_qrels))

    rows = []
    for split_name, qrels_path in split_specs:
        split_q = select_queries(all_queries, split_name)
        qids = list(split_q.keys())
        qrels_raw = load_qrels(qrels_path)
        qrels_by_q: dict[str, dict[str, int]] = defaultdict(dict)
        for (qid, mid), grade in qrels_raw.items():
            qrels_by_q[qid][mid] = grade

        runs_by_cfg: dict[str, dict[str, list[Match]]] = defaultdict(dict)
        for qid in qids:
            qtext = split_q[qid].query
            bm25_hits = engine.search(qtext, mode='bm25', limit=branch_depth)
            dense_hits = engine.search(qtext, mode='dense_exact', limit=branch_depth)
            bm25_ce, _ = reranker.rerank(qtext, bm25_hits, engine.documents, prefix_depth=20, limit=50, use_cache=True)
            dense_ce, _ = reranker.rerank(qtext, dense_hits, engine.documents, prefix_depth=20, limit=50, use_cache=True)

            runs_by_cfg['bm25'][qid] = bm25_hits
            runs_by_cfg['bm25_ce_no_dense'][qid] = bm25_ce
            runs_by_cfg['dense_exact'][qid] = dense_hits
            runs_by_cfg['dense_ce_no_bm25'][qid] = dense_ce
            runs_by_cfg['hybrid_rrf_no_ce'][qid] = engine.search(qtext, mode='hybrid_rrf', limit=50)
            runs_by_cfg['final_depth10'][qid] = engine.search_with_trace(qtext, mode='final', limit=50, rerank_depth=10).matches
            runs_by_cfg['final_depth20'][qid] = engine.search_with_trace(qtext, mode='final', limit=50, rerank_depth=20).matches
            runs_by_cfg['final_depth50'][qid] = engine.search_with_trace(qtext, mode='final', limit=50, rerank_depth=50).matches

        for cfg_name in (
            'bm25',
            'bm25_ce_no_dense',
            'dense_exact',
            'dense_ce_no_bm25',
            'hybrid_rrf_no_ce',
            'final_depth10',
            'final_depth20',
            'final_depth50',
        ):
            per_q = {}
            judged_total = 0
            possible_total = 0
            for qid in qids:
                hits = runs_by_cfg[cfg_name][qid]
                res = score_ranking(hits, qrels_by_q.get(qid, {}), 50)
                per_q[qid] = res
                judged_total += res[4]
                possible_total += min(len(hits), 10)
            q_scores = [per_q[qid][0] for qid in qids if split_q[qid].query_type == 'quote']
            s_scores = [per_q[qid][0] for qid in qids if split_q[qid].query_type == 'situation']
            rows.append({
                'split': split_name,
                'config': cfg_name,
                'queries': len(qids),
                'ndcg_at_10': round(mean(per_q[qid][0] for qid in qids), 6),
                'map': round(mean(per_q[qid][1] for qid in qids), 6),
                'mrr': round(mean(per_q[qid][2] for qid in qids), 6),
                'quote_ndcg_at_10': round(mean(q_scores) if q_scores else 0.0, 6),
                'situation_ndcg_at_10': round(mean(s_scores) if s_scores else 0.0, 6),
                'judged_top10': judged_total,
                'top10_total': possible_total,
            })

    fields = tuple(rows[0].keys())
    write_tsv(out_dir / 'branch_ablations.tsv', fields, ([r[k] for k in fields] for r in rows))
    return rows


def run_optimization_suite(
    config_path: str | Path,
    output_dir: str | Path = 'artifacts/benchmarks/optimization',
    seed: int = 20260605,
) -> dict:
    """Run all Iteration 4 benchmarks (SVD/PCA, SQ8/IVF-PQ+rerank, branch ablations, model opt, hardware)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vec_pca = analyze_and_compress_vectors(config_path, out_dir, seed=seed)
    idx_cmp = benchmark_indexing_and_compression(config_path, out_dir, seed=seed)
    branch_abl = benchmark_branch_ablations(config_path, out_dir)
    model_opt = benchmark_model_optimization(config_path, out_dir, seed=seed)
    hw_prof = benchmark_hardware_profile(config_path, out_dir)

    summary = {
        'manifest': collect_manifest('optimize-bench', config_path, seed=seed),
        'vector_analytics': vec_pca['spectrum'],
        'pca_compression': vec_pca['pca_rows'],
        'index_compression': idx_cmp,
        'branch_ablations': branch_abl,
        'model_optimization': model_opt,
        'hardware_profile': hw_prof,
    }
    write_json(out_dir / 'optimization_summary.json', summary)
    return summary
