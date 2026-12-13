import json
import time
from pathlib import Path

import numpy as np

from .bm25 import Match
from .cache import cache_matches, load_meme_ids, save_meme_ids, save_npy_atomic, sha256_file, write_json
from .dense import DenseExactIndex, rank_scored_rows, validate_query_vector, validate_unit_vectors


class IVFIndex:
    """Custom Inverted File index over unit-normalized vectors using KMeans centroids."""

    def __init__(
        self,
        vectors: np.ndarray,
        meme_ids: list[str],
        centroids: np.ndarray,
        lists: list[np.ndarray],
        build_seconds: float = 0.0,
        seed: int = 20260605,
        n_init: int = 10,
    ):
        self.vectors = validate_unit_vectors(vectors, expected_count=len(meme_ids))
        self.meme_ids = list(meme_ids)
        self.count, self.dim = self.vectors.shape
        self.centroids = np.asarray(centroids, dtype=np.float32)
        if self.centroids.ndim != 2 or self.centroids.shape[1] != self.dim:
            raise ValueError(f'invalid centroids shape {self.centroids.shape}')
        if not np.isfinite(self.centroids).all():
            raise ValueError('centroids contain non-finite values')
        self.n_clusters = self.centroids.shape[0]
        if len(lists) != self.n_clusters:
            raise ValueError(f'expected {self.n_clusters} inverted lists, got {len(lists)}')
        self.lists = [np.asarray(bucket, dtype=np.int32) for bucket in lists]
        self.build_seconds = float(build_seconds)
        self.seed = int(seed)
        self.n_init = int(n_init)

        # Verify partition completeness: every row index appears in exactly one cluster list.
        assigned = np.concatenate(self.lists) if self.count else np.empty(0, dtype=np.int32)
        if len(assigned) != self.count or np.unique(assigned).size != self.count:
            raise ValueError('IVF lists do not form a complete disjoint partition of the corpus')
        if self.count and (int(assigned.min()) != 0 or int(assigned.max()) != self.count - 1):
            raise ValueError('IVF lists contain out-of-range row indices')

        self.row_to_cluster = np.empty(self.count, dtype=np.int32)
        for cluster_id, bucket in enumerate(self.lists):
            self.row_to_cluster[bucket] = cluster_id

    @classmethod
    def build(
        cls,
        vectors: np.ndarray,
        meme_ids: list[str],
        n_clusters: int = 64,
        seed: int = 20260605,
        n_init: int = 10,
    ) -> 'IVFIndex':
        """Fit KMeans ONLY for centroids/assignments and build custom inverted lists."""
        if n_clusters < 1 or n_clusters > len(meme_ids):
            raise ValueError(f'invalid n_clusters={n_clusters} for {len(meme_ids)} documents')
        vectors = validate_unit_vectors(vectors, expected_count=len(meme_ids))

        from sklearn.cluster import KMeans

        t0 = time.perf_counter()
        kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=n_init)
        labels = kmeans.fit_predict(vectors)
        centroids = np.asarray(kmeans.cluster_centers_, dtype=np.float32)

        buckets: list[list[int]] = [[] for _ in range(n_clusters)]
        for row_idx, cluster_id in enumerate(labels.tolist()):
            buckets[cluster_id].append(row_idx)
        lists = [np.array(bucket, dtype=np.int32) for bucket in buckets]
        build_seconds = time.perf_counter() - t0
        return cls(vectors, meme_ids, centroids, lists, build_seconds=build_seconds, seed=seed, n_init=n_init)

    def _centroid_sq_distances(self, q_vec: np.ndarray) -> np.ndarray:
        diff = self.centroids - q_vec
        return np.einsum('ij,ij->i', diff, diff)

    def search_vector(self, query_vector: np.ndarray, limit: int = 50, nprobe: int = 8) -> tuple[list[Match], dict]:
        if not 1 <= nprobe <= self.n_clusters:
            raise ValueError(f'nprobe must be in [1, {self.n_clusters}], got {nprobe}')
        q_vec = validate_query_vector(query_vector, self.dim)
        dists = self._centroid_sq_distances(q_vec)
        order = sorted(range(self.n_clusters), key=lambda cid: (float(dists[cid]), cid))
        probed = order[:nprobe]
        cand_idx = np.concatenate([self.lists[cid] for cid in probed]) if probed else np.empty(0, dtype=np.int32)
        if len(cand_idx) == 0:
            stats = {
                'nprobe': nprobe,
                'centroid_comparisons': self.n_clusters,
                'doc_comparisons': 0,
                'probed_clusters': probed,
                'candidate_fraction': 0.0,
            }
            return [], stats
        scores = self.vectors[cand_idx] @ q_vec
        matches = rank_scored_rows(cand_idx, scores, self.meme_ids, limit)
        stats = {
            'nprobe': nprobe,
            'centroid_comparisons': self.n_clusters,
            'doc_comparisons': int(len(cand_idx)),
            'probed_clusters': probed,
            'candidate_fraction': float(len(cand_idx) / self.count),
        }
        return matches, stats

    def cluster_size_stats(self) -> dict:
        sizes = np.array([len(bucket) for bucket in self.lists], dtype=np.int32)
        return {
            'n_clusters': self.n_clusters,
            'empty_clusters': int(np.count_nonzero(sizes == 0)),
            'min': int(sizes.min()),
            'median': float(np.median(sizes)),
            'mean': float(np.mean(sizes)),
            'max': int(sizes.max()),
        }

    def memory_bytes(self) -> dict:
        vectors_bytes = int(self.vectors.nbytes)
        centroids_bytes = int(self.centroids.nbytes)
        lists_bytes = int(sum(bucket.nbytes for bucket in self.lists) + (self.n_clusters + 1) * 4)
        id_map_bytes = int(sum(len(meme_id.encode('utf-8')) for meme_id in self.meme_ids))
        return {
            'vectors_bytes': vectors_bytes,
            'centroids_bytes': centroids_bytes,
            'lists_bytes': lists_bytes,
            'id_map_bytes': id_map_bytes,
            'index_overhead_bytes': centroids_bytes + lists_bytes,
            'total_bytes': vectors_bytes + centroids_bytes + lists_bytes + id_map_bytes,
        }

    def save(self, directory: str | Path, extra_meta: dict | None = None) -> dict:
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        offsets = np.zeros(self.n_clusters + 1, dtype=np.int32)
        for idx, bucket in enumerate(self.lists):
            offsets[idx + 1] = offsets[idx] + len(bucket)
        indices = np.concatenate(self.lists) if self.count else np.empty(0, dtype=np.int32)

        save_npy_atomic(target / 'centroids.npy', self.centroids)
        save_npy_atomic(target / 'list_offsets.npy', offsets)
        save_npy_atomic(target / 'list_indices.npy', indices)
        save_meme_ids(target / 'meme_ids.tsv', self.meme_ids)

        meta = {
            'n_clusters': self.n_clusters,
            'seed': self.seed,
            'n_init': self.n_init,
            'count': self.count,
            'dim': self.dim,
            'build_seconds': round(self.build_seconds, 4),
            'cluster_sizes': self.cluster_size_stats(),
            'memory_bytes': self.memory_bytes(),
            'centroids_sha256': sha256_file(target / 'centroids.npy'),
            'list_indices_sha256': sha256_file(target / 'list_indices.npy'),
        }
        if extra_meta:
            meta.update(extra_meta)
        write_json(target / 'meta.json', meta)
        return meta

    @classmethod
    def load(cls, directory: str | Path, vectors: np.ndarray, meme_ids: list[str]) -> 'IVFIndex':
        source = Path(directory)
        saved_ids = load_meme_ids(source / 'meme_ids.tsv')
        if saved_ids != meme_ids:
            raise ValueError(f'{source}: meme_ids mismatch with embedding matrix')
        centroids = np.load(source / 'centroids.npy')
        offsets = np.load(source / 'list_offsets.npy')
        indices = np.load(source / 'list_indices.npy')
        meta = json.loads((source / 'meta.json').read_text(encoding='utf-8'))
        lists = [indices[int(offsets[i]):int(offsets[i + 1])] for i in range(len(offsets) - 1)]
        return cls(
            vectors, meme_ids, centroids, lists,
            build_seconds=meta.get('build_seconds', 0.0),
            seed=meta.get('seed', 20260605),
            n_init=meta.get('n_init', 10),
        )


def build_or_load_ivf(
    vectors: np.ndarray,
    meme_ids: list[str],
    vectors_meta: dict,
    output_dir: str | Path,
    n_clusters: int = 64,
    seed: int = 20260605,
    n_init: int = 10,
    force: bool = False,
) -> tuple[IVFIndex, dict]:
    output_dir = Path(output_dir)
    expected = {
        'n_clusters': n_clusters,
        'seed': seed,
        'n_init': n_init,
        'count': len(meme_ids),
        'vectors_sha256': vectors_meta.get('vectors_sha256'),
    }
    required = ('centroids.npy', 'list_offsets.npy', 'list_indices.npy', 'meme_ids.tsv', 'meta.json')
    if not force and all((output_dir / name).is_file() for name in required) and cache_matches(output_dir / 'meta.json', expected):
        index = IVFIndex.load(output_dir, vectors, meme_ids)
        meta = json.loads((output_dir / 'meta.json').read_text(encoding='utf-8'))
        meta['cache_hit'] = True
        return index, meta

    index = IVFIndex.build(vectors, meme_ids, n_clusters=n_clusters, seed=seed, n_init=n_init)
    meta = index.save(output_dir, extra_meta={'vectors_sha256': vectors_meta.get('vectors_sha256')})
    meta['cache_hit'] = False
    return index, meta


def find_boundary_miss(
    exact_index: DenseExactIndex,
    ivf_index: IVFIndex,
    query_vector: np.ndarray,
    query_id: str,
    nprobe: int,
    k: int = 10,
) -> dict | None:
    """Find an exact top-k neighbor missed by IVF at `nprobe` and inspect cluster geometry."""
    exact_hits = exact_index.search_vector(query_vector, limit=k)
    ivf_hits, stats = ivf_index.search_vector(query_vector, limit=k, nprobe=nprobe)
    ivf_ids = {hit.meme_id for hit in ivf_hits}
    q_vec = validate_query_vector(query_vector, ivf_index.dim)
    dists = ivf_index._centroid_sq_distances(q_vec)
    probed = stats['probed_clusters']

    for hit in exact_hits:
        if hit.meme_id not in ivf_ids:
            row_idx = exact_index.row_of(hit.meme_id)
            true_cluster = int(ivf_index.row_to_cluster[row_idx])
            return {
                'query_id': query_id,
                'nprobe': nprobe,
                'missed_meme_id': hit.meme_id,
                'exact_rank': hit.rank,
                'exact_cosine': hit.score,
                'true_cluster': true_cluster,
                'true_cluster_sq_dist': float(dists[true_cluster]),
                'true_cluster_rank_among_centroids': int(
                    sorted(range(ivf_index.n_clusters), key=lambda c: (float(dists[c]), c)).index(true_cluster) + 1
                ),
                'probed_clusters': [
                    {'cluster_id': cid, 'sq_dist': float(dists[cid])}
                    for cid in probed
                ],
                'ivf_topk_min_cosine': ivf_hits[-1].score if ivf_hits else None,
            }
    return None
