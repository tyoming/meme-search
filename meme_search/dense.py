import json
import time
from pathlib import Path

import numpy as np

from .bm25 import Match
from .cache import cache_matches, load_meme_ids, save_meme_ids, save_npy_atomic, sha256_file, write_json

MINILM_MODEL_ID = 'sentence-transformers/all-MiniLM-L6-v2'
MINILM_REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
MINILM_DIM = 384


def normalize_rows(array: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """L2-normalize a 1D or 2D array to float32 unit vectors."""
    arr = np.asarray(array, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError('vector array contains non-finite values')
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        if norm <= tol:
            raise ValueError('cannot normalize zero-norm vector')
        return (arr / norm).astype(np.float32, copy=False)
    if arr.ndim == 2:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        if np.any(norms <= tol):
            bad = int(np.argmax(norms <= tol))
            raise ValueError(f'zero-norm vector at row {bad}')
        return (arr / norms).astype(np.float32, copy=False)
    raise ValueError(f'expected 1D or 2D vector array, got shape {arr.shape}')


def validate_unit_vectors(
    vectors: np.ndarray,
    expected_dim: int | None = None,
    expected_count: int | None = None,
    tol: float = 1e-4,
) -> np.ndarray:
    """Verify shape, dtype, finiteness, and unit L2 norm of an embedding matrix."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f'expected 2D embedding matrix, got shape {arr.shape}')
    if expected_count is not None and arr.shape[0] != expected_count:
        raise ValueError(f'expected {expected_count} rows, got {arr.shape[0]}')
    if expected_dim is not None and arr.shape[1] != expected_dim:
        raise ValueError(f'expected dim {expected_dim}, got {arr.shape[1]}')
    if not np.isfinite(arr).all():
        raise ValueError('embedding matrix contains non-finite values')
    norms = np.linalg.norm(arr, axis=1)
    if np.any(np.abs(norms - 1.0) > tol):
        max_dev = float(np.max(np.abs(norms - 1.0)))
        raise ValueError(f'embedding norms deviate from 1.0 (max |norm - 1| = {max_dev:.6g})')
    return arr


def validate_query_vector(query_vector: np.ndarray, expected_dim: int, tol: float = 1e-4) -> np.ndarray:
    """Validate and normalize a 1D query vector."""
    vec = np.asarray(query_vector, dtype=np.float32)
    if vec.ndim != 1 or vec.shape[0] != expected_dim:
        raise ValueError(f'expected 1D query vector of dim {expected_dim}, got {vec.shape}')
    if not np.isfinite(vec).all():
        raise ValueError('query vector contains non-finite values')
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        raise ValueError('query vector has zero norm')
    if abs(norm - 1.0) > tol:
        vec = (vec / norm).astype(np.float32)
    return vec


def rank_scored_rows(
    row_indices: np.ndarray,
    scores: np.ndarray,
    meme_ids: list[str],
    limit: int,
) -> list[Match]:
    """Return top-`limit` Match entries sorted deterministically by (-score, meme_id)."""
    if limit < 1:
        raise ValueError('search limit must be positive')
    if len(row_indices) == 0:
        return []
    if not np.isfinite(scores).all():
        raise ValueError('similarity scores contain non-finite values')
    if len(scores) > limit:
        kth_score = float(np.partition(scores, len(scores) - limit)[len(scores) - limit])
        mask = scores >= kth_score
        cand_rows = row_indices[mask]
        cand_scores = scores[mask]
    else:
        cand_rows = row_indices
        cand_scores = scores
    pairs = [
        (float(score), meme_ids[int(row_idx)])
        for row_idx, score in zip(cand_rows.tolist(), cand_scores.tolist())
    ]
    pairs.sort(key=lambda item: (-item[0], item[1]))
    return [Match(meme_id, rank, score) for rank, (score, meme_id) in enumerate(pairs[:limit], 1)]


class MiniLMEncoder:
    """Frozen sentence-transformers/all-MiniLM-L6-v2 bi-encoder for CPU inference."""

    def __init__(
        self,
        model_id: str = MINILM_MODEL_ID,
        revision: str = MINILM_REVISION,
        device: str = 'cpu',
        threads: int = 8,
        batch_size: int = 64,
        local_files_only: bool = False,
    ):
        self.model_id = model_id
        self.revision = revision
        self.device = device
        self.threads = threads
        self.batch_size = batch_size
        self.local_files_only = local_files_only
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(self.threads)
        self._model = SentenceTransformer(
            self.model_id,
            revision=self.revision,
            device=self.device,
            local_files_only=self.local_files_only,
        )
        return self._model

    def encode_texts(self, texts: list[str], batch_size: int | None = None) -> np.ndarray:
        if not texts:
            return np.empty((0, MINILM_DIM), dtype=np.float32)
        model = self._load()
        bs = batch_size or self.batch_size
        vectors = model.encode(
            texts,
            batch_size=bs,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return validate_unit_vectors(np.asarray(vectors, dtype=np.float32), expected_dim=MINILM_DIM)

    def encode_query(self, query: str) -> np.ndarray | None:
        if not query or not query.strip():
            return None
        vectors = self.encode_texts([query], batch_size=1)
        return validate_query_vector(vectors[0], MINILM_DIM)


class DenseExactIndex:
    """Exact cosine similarity index over unit-normalized float32 embeddings."""

    def __init__(self, vectors: np.ndarray, meme_ids: list[str]):
        if len(meme_ids) != len(set(meme_ids)):
            raise ValueError('duplicate meme_ids in DenseExactIndex')
        self.vectors = validate_unit_vectors(vectors, expected_count=len(meme_ids))
        self.meme_ids = list(meme_ids)
        self.dim = self.vectors.shape[1]
        self.count = self.vectors.shape[0]
        self._all_rows = np.arange(self.count, dtype=np.int32)
        self._id_to_row = {meme_id: idx for idx, meme_id in enumerate(self.meme_ids)}

    def row_of(self, meme_id: str) -> int:
        return self._id_to_row[meme_id]

    def search_vector(self, query_vector: np.ndarray, limit: int = 50) -> list[Match]:
        if limit < 1:
            raise ValueError('search limit must be positive')
        q_vec = validate_query_vector(query_vector, self.dim)
        scores = self.vectors @ q_vec
        return rank_scored_rows(self._all_rows, scores, self.meme_ids, limit)

    def score_subset(self, query_vector: np.ndarray, subset_ids: list[str]) -> dict[str, float]:
        q_vec = validate_query_vector(query_vector, self.dim)
        rows = np.array([self._id_to_row[meme_id] for meme_id in subset_ids], dtype=np.int32)
        scores = self.vectors[rows] @ q_vec
        return {meme_id: float(score) for meme_id, score in zip(subset_ids, scores.tolist())}


def check_corpus_thumbnails(documents: dict, corpus_manifest_path: str | Path) -> None:
    corpus_dir = Path(corpus_manifest_path).resolve().parent
    missing = [
        doc.meme_id for doc in documents.values()
        if not (corpus_dir / doc.image_path).is_file()
    ]
    if missing:
        raise ValueError(f'{len(missing)} corpus thumbnails missing (first: {missing[0]})')


def build_or_load_minilm_embeddings(
    documents: dict,
    corpus_manifest_path: str | Path,
    output_dir: str | Path,
    encoder: MiniLMEncoder | None = None,
    force: bool = False,
    check_thumbnails: bool = True,
) -> tuple[np.ndarray, list[str], dict]:
    """Build or load L2-normalized MiniLM embeddings aligned row-by-row with corpus.jsonl."""
    output_dir = Path(output_dir)
    corpus_manifest_path = Path(corpus_manifest_path)
    if check_thumbnails:
        check_corpus_thumbnails(documents, corpus_manifest_path)

    meme_ids = list(documents.keys())
    corpus_sha = sha256_file(corpus_manifest_path)
    encoder = encoder or MiniLMEncoder()
    expected_meta = {
        'model_id': encoder.model_id,
        'revision': encoder.revision,
        'corpus_sha256': corpus_sha,
        'count': len(meme_ids),
        'dim': MINILM_DIM,
        'dtype': 'float32',
        'normalized': True,
        'preprocessing': 'corpus_text_as_is',
    }
    vec_path = output_dir / 'vectors.npy'
    ids_path = output_dir / 'meme_ids.tsv'
    meta_path = output_dir / 'meta.json'

    if not force and vec_path.is_file() and ids_path.is_file() and cache_matches(meta_path, expected_meta):
        loaded_ids = load_meme_ids(ids_path)
        if loaded_ids == meme_ids:
            vectors = validate_unit_vectors(np.load(vec_path), expected_dim=MINILM_DIM, expected_count=len(meme_ids))
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            meta['cache_hit'] = True
            return vectors, loaded_ids, meta

    texts = [documents[meme_id].text for meme_id in meme_ids]
    t0 = time.perf_counter()
    vectors = encoder.encode_texts(texts)
    t_encode = time.perf_counter() - t0

    t_save0 = time.perf_counter()
    save_npy_atomic(vec_path, vectors)
    save_meme_ids(ids_path, meme_ids)
    meta = dict(expected_meta)
    meta.update({
        'encode_seconds': round(t_encode, 4),
        'vectors_bytes': vec_path.stat().st_size,
        'vectors_sha256': sha256_file(vec_path),
        'meme_ids_sha256': sha256_file(ids_path),
        'batch_size': encoder.batch_size,
        'threads': encoder.threads,
    })
    meta['save_seconds'] = round(time.perf_counter() - t_save0, 4)
    write_json(meta_path, meta)
    meta['cache_hit'] = False
    return vectors, meme_ids, meta


def embedding_diagnostics(
    vectors: np.ndarray,
    meme_ids: list[str],
    query_vectors: dict[str, np.ndarray],
    top_k: int = 10,
) -> dict:
    """Summarize query-doc cosine distribution and top-k hubness across queries."""
    if not query_vectors:
        return {'queries': 0}
    index = DenseExactIndex(vectors, meme_ids)
    q_matrix = np.stack([validate_query_vector(vec, index.dim) for vec in query_vectors.values()])
    sims = q_matrix @ index.vectors.T  # shape (Q, N)
    top_counts: dict[str, int] = {}
    for q_idx in range(len(query_vectors)):
        hits = index.search_vector(q_matrix[q_idx], limit=top_k)
        for hit in hits:
            top_counts[hit.meme_id] = top_counts.get(hit.meme_id, 0) + 1
    top_hubs = sorted(top_counts.items(), key=lambda item: (-item[1], item[0]))[:10]
    flat = sims.ravel()
    return {
        'queries': len(query_vectors),
        'corpus_size': index.count,
        'cosine_mean': float(np.mean(flat)),
        'cosine_std': float(np.std(flat)),
        'cosine_p50': float(np.percentile(flat, 50)),
        'cosine_p95': float(np.percentile(flat, 95)),
        'cosine_max': float(np.max(flat)),
        'unique_docs_in_topk': len(top_counts),
        'max_topk_appearances': top_hubs[0][1] if top_hubs else 0,
        'top_hubs': [{'meme_id': meme_id, 'count': count} for meme_id, count in top_hubs],
    }
