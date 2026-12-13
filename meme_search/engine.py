import hashlib
import random
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .bm25 import BM25, Match
from .clip_encoder import (
    CLIP_REVISION, CLIP_REPO_ID, CLIP_TEXT_FILE, CLIP_VISION_FILE,
    CLIPOnnxEncoder, build_or_load_clip_embeddings,
)
from .dense import (
    MINILM_MODEL_ID, MINILM_REVISION, DenseExactIndex, MiniLMEncoder, build_or_load_minilm_embeddings,
)
from .formats import load_corpus
from .fusion import rrf_fuse, visual_rank_fuse, weighted_minmax_fuse
from .ivf import IVFIndex, build_or_load_ivf
from .reranker import CROSS_ENCODER_MODEL_ID, CROSS_ENCODER_REVISION, CrossEncoderReranker

UI_MODES = ('bm25', 'dense_exact', 'hybrid_rrf', 'final')
MAIN_RUN_MODES = ('bm25', 'dense_exact', 'hybrid_rrf', 'final', 'final_weighted')
CLIP_RUN_MODES = ('clip_image', 'clip_candidates', 'clip_rerank', 'clip_both')
ALL_MODES = (
    'bm25', 'dense_exact', 'dense_ivf', 'hybrid_rrf', 'hybrid_rrf_exact',
    'final', 'final_weighted', 'clip_image', 'clip_candidates',
    'clip_rerank', 'clip_both', 'clip_rerank_shuffled',
)

DEFAULT_CONFIG_PATH = Path('configs/final.toml')


@dataclass
class SearchResult:
    query: str
    mode: str
    matches: list[Match]
    timings_ms: dict[str, float] = field(default_factory=dict)
    stages: dict[str, list[Match]] = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)


def _stable_query_seed(base_seed: int, key: str) -> int:
    digest = hashlib.sha256(f'{base_seed}:{key}'.encode('utf-8')).digest()
    return int.from_bytes(digest[:8], 'big')


class SearchEngine:
    """Unified lazy-loading search engine serving BM25, Dense, IVF, Hybrid, Final, and CLIP modes."""

    def __init__(self, config: dict, corpus_path: str | Path | None = None):
        self.config = config
        corpus_cfg = config.get('corpus', {})
        if corpus_path is not None:
            self.corpus_path = Path(corpus_path)
        elif 'manifest' in corpus_cfg:
            self.corpus_path = Path(corpus_cfg['manifest'])
        else:
            eval_out = Path(config.get('evaluation', {}).get('output', 'artifacts/cp2'))
            self.corpus_path = eval_out / 'corpus/corpus.jsonl'
        self.documents = load_corpus(self.corpus_path)

        self._bm25: BM25 | None = None
        self._minilm_encoder: MiniLMEncoder | None = None
        self._minilm_vectors = None
        self._minilm_ids: list[str] | None = None
        self._minilm_meta: dict | None = None
        self._dense_exact: DenseExactIndex | None = None
        self._ivf: IVFIndex | None = None
        self._ivf_meta: dict | None = None
        self._reranker: CrossEncoderReranker | None = None
        self._clip_encoder: CLIPOnnxEncoder | None = None
        self._clip_indexes: dict[str, DenseExactIndex] = {}
        self._clip_meta: dict[str, dict] = {}

    @classmethod
    def from_config(cls, config_path: str | Path = DEFAULT_CONFIG_PATH, corpus_path: str | Path | None = None) -> 'SearchEngine':
        with Path(config_path).open('rb') as handle:
            config = tomllib.load(handle)
        return cls(config, corpus_path=corpus_path)

    def _get_bm25(self) -> BM25:
        if self._bm25 is None:
            bm25_cfg = self.config.get('bm25', {})
            self._bm25 = BM25(self.documents, k1=bm25_cfg.get('k1', 1.2), b=bm25_cfg.get('b', 0.75))
        return self._bm25

    def _get_minilm_encoder(self) -> MiniLMEncoder:
        if self._minilm_encoder is None:
            cfg = self.config.get('dense', {})
            self._minilm_encoder = MiniLMEncoder(
                model_id=cfg.get('model_id', MINILM_MODEL_ID),
                revision=cfg.get('revision', MINILM_REVISION),
                threads=int(cfg.get('threads', 8)),
                batch_size=int(cfg.get('batch_size', 64)),
                local_files_only=bool(cfg.get('local_files_only', False)),
            )
        return self._minilm_encoder

    def _ensure_minilm_index(self) -> DenseExactIndex:
        if self._dense_exact is None:
            cfg = self.config.get('dense', {})
            out_dir = Path(cfg.get('output', 'artifacts/embeddings/minilm'))
            vectors, meme_ids, meta = build_or_load_minilm_embeddings(
                self.documents,
                self.corpus_path,
                out_dir,
                encoder=self._get_minilm_encoder(),
                check_thumbnails=False,
            )
            self._minilm_vectors = vectors
            self._minilm_ids = meme_ids
            self._minilm_meta = meta
            self._dense_exact = DenseExactIndex(vectors, meme_ids)
        return self._dense_exact

    def _ensure_ivf_index(self) -> IVFIndex:
        if self._ivf is None:
            self._ensure_minilm_index()
            cfg = self.config.get('ivf', {})
            out_dir = Path(cfg.get('output', 'artifacts/indexes/ivf_minilm_64'))
            self._ivf, self._ivf_meta = build_or_load_ivf(
                self._minilm_vectors,
                self._minilm_ids,
                self._minilm_meta,
                out_dir,
                n_clusters=int(cfg.get('n_clusters', 64)),
                seed=int(cfg.get('seed', 20260605)),
                n_init=int(cfg.get('n_init', 10)),
            )
        return self._ivf

    def _get_reranker(self) -> CrossEncoderReranker:
        if self._reranker is None:
            cfg = self.config.get('reranker', {})
            self._reranker = CrossEncoderReranker(
                model_id=cfg.get('model_id', CROSS_ENCODER_MODEL_ID),
                revision=cfg.get('revision', CROSS_ENCODER_REVISION),
                threads=int(cfg.get('threads', 8)),
                batch_size=int(cfg.get('batch_size', 32)),
                cache_path=cfg.get('cache_path', 'artifacts/cache/cross_encoder_scores.json'),
                local_files_only=bool(cfg.get('local_files_only', False)),
            )
        return self._reranker

    def _get_clip_encoder(self) -> CLIPOnnxEncoder:
        if self._clip_encoder is None:
            cfg = self.config.get('clip', {})
            self._clip_encoder = CLIPOnnxEncoder(
                model_dir=cfg.get('model_dir', 'artifacts/clip/models'),
                repo_id=cfg.get('repo_id', CLIP_REPO_ID),
                revision=cfg.get('revision', CLIP_REVISION),
                vision_file=cfg.get('vision_file', CLIP_VISION_FILE),
                text_file=cfg.get('text_file', CLIP_TEXT_FILE),
                threads=int(cfg.get('threads', 8)),
                batch_size=int(cfg.get('batch_size', 16)),
                local_files_only=bool(cfg.get('local_files_only', False)),
            )
        return self._clip_encoder

    def _ensure_clip_index(self, variant: str | None = None) -> DenseExactIndex:
        cfg = self.config.get('clip', {})
        chosen = variant or cfg.get('variant', 'A')
        if chosen not in ('A', 'B'):
            raise ValueError(f'unknown CLIP variant {chosen!r}')
        if chosen not in self._clip_indexes:
            out_key = 'output_a' if chosen == 'A' else 'output_b'
            default_out = f'artifacts/embeddings/clip_{chosen.lower()}'
            out_dir = Path(cfg.get(out_key, default_out))
            vectors, meme_ids, meta = build_or_load_clip_embeddings(
                self.documents,
                self.corpus_path,
                variant=chosen,
                output_dir=out_dir,
                encoder=self._get_clip_encoder(),
            )
            self._clip_indexes[chosen] = DenseExactIndex(vectors, meme_ids)
            self._clip_meta[chosen] = meta
        return self._clip_indexes[chosen]

    def preload(self, modes: tuple[str, ...] | list[str] = ALL_MODES, clip_variant: str | None = None) -> None:
        """Eagerly load models and indexes needed for `modes` (useful before latency benchmarks)."""
        mode_set = set(modes)
        if mode_set & {'bm25', 'hybrid_rrf', 'hybrid_rrf_exact', 'final', 'final_weighted', 'clip_candidates', 'clip_rerank', 'clip_both', 'clip_rerank_shuffled'}:
            self._get_bm25()
        if mode_set & {'dense_exact', 'dense_ivf', 'hybrid_rrf', 'hybrid_rrf_exact', 'final', 'final_weighted', 'clip_candidates', 'clip_rerank', 'clip_both', 'clip_rerank_shuffled'}:
            self._ensure_minilm_index()
            self._get_minilm_encoder()._load()
        if mode_set & {'dense_ivf', 'hybrid_rrf', 'final', 'final_weighted', 'clip_candidates', 'clip_rerank', 'clip_both', 'clip_rerank_shuffled'}:
            self._ensure_ivf_index()
        if mode_set & {'final', 'final_weighted', 'clip_candidates', 'clip_rerank', 'clip_both', 'clip_rerank_shuffled'}:
            self._get_reranker()._load()
        if mode_set & {'clip_image', 'clip_candidates', 'clip_rerank', 'clip_both', 'clip_rerank_shuffled'}:
            self._ensure_clip_index(clip_variant)
            self._get_clip_encoder().encode_query('warmup')

    def flush_caches(self) -> None:
        if self._reranker is not None:
            self._reranker.flush_cache()

    def search(self, query: str, mode: str = 'bm25', limit: int = 10) -> list[Match]:
        """Public retrieval contract `search(query, mode, limit)` returning `Match(meme_id, rank, score)`."""
        return self.search_with_trace(query, mode=mode, limit=limit).matches

    def search_with_trace(
        self,
        query: str,
        mode: str = 'final',
        limit: int = 50,
        *,
        nprobe: int | None = None,
        rerank_depth: int | None = None,
        bm25_weight: float | None = None,
        clip_variant: str | None = None,
        use_ce_cache: bool = True,
        query_id: str | None = None,
        seed: int = 20260605,
    ) -> SearchResult:
        if mode not in ALL_MODES:
            raise ValueError(f'unknown mode {mode!r}; expected one of {ALL_MODES}')
        if limit < 1:
            raise ValueError('search limit must be positive')

        fusion_cfg = self.config.get('fusion', {})
        ivf_cfg = self.config.get('ivf', {})
        rerank_cfg = self.config.get('reranker', {})

        branch_depth = max(limit, int(fusion_cfg.get('branch_depth', 50)))
        rrf_k = int(fusion_cfg.get('rrf_k', 60))
        eff_nprobe = int(ivf_cfg.get('nprobe', 8) if nprobe is None else nprobe)
        eff_rerank_depth = int(rerank_cfg.get('prefix_depth', 20) if rerank_depth is None else rerank_depth)
        eff_bm25_weight = float(fusion_cfg.get('bm25_weight', 0.5) if bm25_weight is None else bm25_weight)

        t_total0 = time.perf_counter()
        timings_ms: dict[str, float] = {}
        stages: dict[str, list[Match]] = {}
        diagnostics: dict = {}

        if not query or not query.strip():
            timings_ms['total_ms'] = round((time.perf_counter() - t_total0) * 1000.0, 4)
            return SearchResult(query=query, mode=mode, matches=[], timings_ms=timings_ms, stages=stages, diagnostics={'empty_query': True})

        need_bm25 = mode in {
            'bm25', 'hybrid_rrf', 'hybrid_rrf_exact', 'final', 'final_weighted',
            'clip_candidates', 'clip_rerank', 'clip_both', 'clip_rerank_shuffled',
        }
        need_minilm = mode in {
            'dense_exact', 'dense_ivf', 'hybrid_rrf', 'hybrid_rrf_exact', 'final',
            'final_weighted', 'clip_candidates', 'clip_rerank', 'clip_both', 'clip_rerank_shuffled',
        }
        need_exact = mode in {'dense_exact', 'hybrid_rrf_exact'}
        need_ivf = mode in {
            'dense_ivf', 'hybrid_rrf', 'final', 'final_weighted',
            'clip_candidates', 'clip_rerank', 'clip_both', 'clip_rerank_shuffled',
        }
        need_clip_branch = mode in {'clip_image', 'clip_candidates', 'clip_both'}
        need_clip_rerank = mode in {'clip_rerank', 'clip_both', 'clip_rerank_shuffled'}

        if need_bm25:
            t0 = time.perf_counter()
            bm25_hits = self._get_bm25().search(query, limit=branch_depth)
            timings_ms['bm25_ms'] = round((time.perf_counter() - t0) * 1000.0, 4)
            stages['bm25'] = bm25_hits

        q_minilm = None
        if need_minilm:
            t0 = time.perf_counter()
            q_minilm = self._get_minilm_encoder().encode_query(query)
            timings_ms['minilm_encode_ms'] = round((time.perf_counter() - t0) * 1000.0, 4)

        if need_exact:
            exact_index = self._ensure_minilm_index()
            t0 = time.perf_counter()
            exact_hits = exact_index.search_vector(q_minilm, limit=branch_depth) if q_minilm is not None else []
            timings_ms['dense_exact_ms'] = round((time.perf_counter() - t0) * 1000.0, 4)
            stages['dense_exact'] = exact_hits

        if need_ivf:
            ivf_index = self._ensure_ivf_index()
            t0 = time.perf_counter()
            if q_minilm is not None:
                ivf_hits, ivf_stats = ivf_index.search_vector(q_minilm, limit=branch_depth, nprobe=eff_nprobe)
            else:
                ivf_hits, ivf_stats = [], {}
            timings_ms['dense_ivf_ms'] = round((time.perf_counter() - t0) * 1000.0, 4)
            stages['dense_ivf'] = ivf_hits
            diagnostics['ivf'] = ivf_stats

        q_clip = None
        clip_index = None
        if need_clip_branch or need_clip_rerank:
            clip_index = self._ensure_clip_index(clip_variant)
            t0 = time.perf_counter()
            q_clip = self._get_clip_encoder().encode_query(query)
            timings_ms['clip_encode_ms'] = round((time.perf_counter() - t0) * 1000.0, 4)

        if need_clip_branch:
            t0 = time.perf_counter()
            clip_hits = clip_index.search_vector(q_clip, limit=branch_depth) if q_clip is not None else []
            timings_ms['clip_search_ms'] = round((time.perf_counter() - t0) * 1000.0, 4)
            stages['clip_image'] = clip_hits

        # Single-branch modes
        if mode in {'bm25', 'dense_exact', 'dense_ivf', 'clip_image'}:
            selected = stages[mode][:limit]
            timings_ms['total_ms'] = round((time.perf_counter() - t_total0) * 1000.0, 4)
            return SearchResult(query=query, mode=mode, matches=selected, timings_ms=timings_ms, stages=stages, diagnostics=diagnostics)

        # Fusion stage
        t_fuse0 = time.perf_counter()
        if mode in {'hybrid_rrf', 'final', 'clip_rerank', 'clip_rerank_shuffled'}:
            fused = rrf_fuse([stages['bm25'], stages['dense_ivf']], k=rrf_k, limit=branch_depth)
        elif mode == 'hybrid_rrf_exact':
            fused = rrf_fuse([stages['bm25'], stages['dense_exact']], k=rrf_k, limit=branch_depth)
        elif mode == 'final_weighted':
            fused = weighted_minmax_fuse(stages['bm25'], stages['dense_ivf'], weight_a=eff_bm25_weight, limit=branch_depth)
        elif mode in {'clip_candidates', 'clip_both'}:
            fused = rrf_fuse([stages['bm25'], stages['dense_ivf'], stages['clip_image']], k=rrf_k, limit=branch_depth)
        else:
            raise AssertionError(f'unhandled fusion mode {mode}')
        timings_ms['fusion_ms'] = round((time.perf_counter() - t_fuse0) * 1000.0, 4)
        stages['fused'] = fused

        if mode in {'hybrid_rrf', 'hybrid_rrf_exact'}:
            timings_ms['total_ms'] = round((time.perf_counter() - t_total0) * 1000.0, 4)
            return SearchResult(query=query, mode=mode, matches=fused[:limit], timings_ms=timings_ms, stages=stages, diagnostics=diagnostics)

        # Cross-encoder rerank stage
        reranker = self._get_reranker()
        t_rerank0 = time.perf_counter()
        reranked, ce_diag = reranker.rerank(
            query,
            fused,
            self.documents,
            prefix_depth=eff_rerank_depth,
            limit=max(limit, branch_depth),
            use_cache=use_ce_cache,
        )
        timings_ms['rerank_ms'] = round((time.perf_counter() - t_rerank0) * 1000.0, 4)
        stages['reranked'] = reranked
        diagnostics['rerank'] = ce_diag

        if mode in {'final', 'final_weighted', 'clip_candidates'}:
            timings_ms['total_ms'] = round((time.perf_counter() - t_total0) * 1000.0, 4)
            return SearchResult(query=query, mode=mode, matches=reranked[:limit], timings_ms=timings_ms, stages=stages, diagnostics=diagnostics)

        # Visual reranking over the fixed prefix of `fused` (using CE scores + CLIP cosine on all prefix items)
        t_vrerank0 = time.perf_counter()
        prefix = fused[:eff_rerank_depth]
        tail = fused[eff_rerank_depth:]
        prefix_ids = [hit.meme_id for hit in prefix]
        ce_scores = ce_diag['prefix_scores']
        real_clip_scores = clip_index.score_subset(q_clip, prefix_ids) if (q_clip is not None and prefix_ids) else {}

        if mode == 'clip_rerank_shuffled':
            shuffled_ids = list(prefix_ids)
            rng = random.Random(_stable_query_seed(seed, query_id or query))
            rng.shuffle(shuffled_ids)
            clip_scores = {
                orig_id: real_clip_scores[shuffled_id]
                for orig_id, shuffled_id in zip(prefix_ids, shuffled_ids)
            }
            diagnostics['shuffled_mapping'] = list(zip(prefix_ids, shuffled_ids))
        else:
            clip_scores = real_clip_scores

        vis_prefix = visual_rank_fuse(prefix, ce_scores, clip_scores, k=rrf_k, include_visual=True)
        combined = vis_prefix + [
            Match(hit.meme_id, len(vis_prefix) + offset, hit.score)
            for offset, hit in enumerate(tail, 1)
        ]
        timings_ms['visual_rerank_ms'] = round((time.perf_counter() - t_vrerank0) * 1000.0, 4)
        stages['visual_reranked'] = combined
        diagnostics['visual_prefix_clip_scores'] = clip_scores
        timings_ms['total_ms'] = round((time.perf_counter() - t_total0) * 1000.0, 4)
        return SearchResult(
            query=query,
            mode=mode,
            matches=combined[:limit],
            timings_ms=timings_ms,
            stages=stages,
            diagnostics=diagnostics,
        )


_ENGINE_CACHE: dict[tuple[str, str | None], SearchEngine] = {}


def search(
    query: str,
    mode: str = 'bm25',
    limit: int = 10,
    config: str | Path = DEFAULT_CONFIG_PATH,
    corpus_path: str | Path | None = None,
) -> list[Match]:
    """Module-level `search(query, mode, limit)` helper with cached SearchEngine for UI integration."""
    key = (str(Path(config)), str(corpus_path) if corpus_path else None)
    engine = _ENGINE_CACHE.get(key)
    if engine is None:
        engine = SearchEngine.from_config(config, corpus_path=corpus_path)
        _ENGINE_CACHE[key] = engine
    return engine.search(query, mode=mode, limit=limit)
