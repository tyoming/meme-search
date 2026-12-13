import json
from pathlib import Path

from .bm25 import Match
from .cache import sha256_text, write_json

CROSS_ENCODER_MODEL_ID = 'cross-encoder/ms-marco-MiniLM-L6-v2'
CROSS_ENCODER_REVISION = '233902d25c440f23af6f7d6e94d2946bac0bee0a'


class CrossEncoderReranker:
    """Frozen cross-encoder reranker with prefix-only reordering and persistent score cache."""

    def __init__(
        self,
        model_id: str = CROSS_ENCODER_MODEL_ID,
        revision: str = CROSS_ENCODER_REVISION,
        device: str = 'cpu',
        threads: int = 8,
        batch_size: int = 32,
        cache_path: str | Path | None = None,
        local_files_only: bool = False,
    ):
        self.model_id = model_id
        self.revision = revision
        self.device = device
        self.threads = threads
        self.batch_size = batch_size
        self.cache_path = Path(cache_path) if cache_path else None
        self.local_files_only = local_files_only
        self._model = None
        self._cache: dict[str, float] | None = None
        self._dirty = False

    def _load(self):
        if self._model is not None:
            return self._model
        import torch
        from sentence_transformers import CrossEncoder

        torch.set_num_threads(self.threads)
        self._model = CrossEncoder(
            self.model_id,
            revision=self.revision,
            device=self.device,
            local_files_only=self.local_files_only,
        )
        return self._model

    def _load_cache(self) -> dict[str, float]:
        if self._cache is not None:
            return self._cache
        if self.cache_path and self.cache_path.is_file():
            try:
                raw = json.loads(self.cache_path.read_text(encoding='utf-8'))
                if isinstance(raw, dict):
                    self._cache = {str(k): float(v) for k, v in raw.items()}
                    return self._cache
            except (OSError, json.JSONDecodeError, ValueError):
                pass
        self._cache = {}
        return self._cache

    def flush_cache(self) -> None:
        if self.cache_path and self._dirty and self._cache is not None:
            write_json(self.cache_path, self._cache)
            self._dirty = False

    def _cache_key(self, query: str, meme_id: str, doc_text: str) -> str:
        return f'{self.revision}\t{sha256_text(query)}\t{meme_id}\t{sha256_text(doc_text)}'

    def score_pairs(
        self,
        query: str,
        meme_ids: list[str],
        documents: dict,
        use_cache: bool = True,
    ) -> dict[str, float]:
        if not meme_ids:
            return {}
        cache = self._load_cache() if (use_cache and self.cache_path) else {}
        scores: dict[str, float] = {}
        missing_ids: list[str] = []
        missing_pairs: list[tuple[str, str]] = []
        for meme_id in meme_ids:
            text = documents[meme_id].text
            key = self._cache_key(query, meme_id, text)
            if use_cache and key in cache:
                scores[meme_id] = cache[key]
            else:
                missing_ids.append(meme_id)
                missing_pairs.append((query, text))

        if missing_pairs:
            model = self._load()
            preds = model.predict(missing_pairs, batch_size=self.batch_size, show_progress_bar=False)
            for meme_id, value in zip(missing_ids, preds):
                score = float(value)
                scores[meme_id] = score
                if use_cache and self.cache_path:
                    key = self._cache_key(query, meme_id, documents[meme_id].text)
                    self._cache[key] = score
                    self._dirty = True
        return scores

    def rerank(
        self,
        query: str,
        candidates: list[Match],
        documents: dict,
        prefix_depth: int = 20,
        limit: int = 50,
        use_cache: bool = True,
    ) -> tuple[list[Match], dict]:
        """Rerank `candidates[:prefix_depth]` preserving input order on ties; append untouched tail."""
        if prefix_depth < 0:
            raise ValueError('prefix_depth must be non-negative')
        if limit < 1:
            raise ValueError('limit must be positive')
        if not candidates or prefix_depth == 0:
            trimmed = candidates[:limit]
            return [Match(hit.meme_id, rank, hit.score) for rank, hit in enumerate(trimmed, 1)], {
                'prefix_count': 0,
                'ties_in_prefix': 0,
                'tie_crosses_top10': False,
                'top10_changed_count': 0,
                'prefix_scores': {},
            }

        prefix = candidates[:prefix_depth]
        tail = candidates[prefix_depth:]
        prefix_ids = [hit.meme_id for hit in prefix]
        ce_scores = self.score_pairs(query, prefix_ids, documents, use_cache=use_cache)

        ordered_prefix = sorted(
            enumerate(prefix),
            key=lambda item: (-ce_scores[item[1].meme_id], item[0]),
        )
        reranked_prefix = [
            Match(hit.meme_id, rank, ce_scores[hit.meme_id])
            for rank, (_, hit) in enumerate(ordered_prefix, 1)
        ]

        # Tie diagnostics inside prefix and across top-10 boundary.
        sorted_scores = [ce_scores[hit.meme_id] for hit in reranked_prefix]
        ties_in_prefix = sum(sorted_scores[i] == sorted_scores[i + 1] for i in range(len(sorted_scores) - 1))
        tie_crosses_top10 = len(sorted_scores) > 10 and sorted_scores[9] == sorted_scores[10]

        before_top10 = [hit.meme_id for hit in prefix[:10]]
        after_top10 = [hit.meme_id for hit in reranked_prefix[:10]]
        top10_changed_count = sum(a != b for a, b in zip(before_top10, after_top10))

        combined = reranked_prefix + [
            Match(hit.meme_id, len(reranked_prefix) + offset, hit.score)
            for offset, hit in enumerate(tail, 1)
        ]
        final = combined[:limit]
        return final, {
            'prefix_count': len(prefix),
            'ties_in_prefix': ties_in_prefix,
            'tie_crosses_top10': tie_crosses_top10,
            'top1_changed': bool(before_top10 and after_top10 and before_top10[0] != after_top10[0]),
            'top10_changed_count': top10_changed_count,
            'prefix_scores': ce_scores,
        }
