from collections import defaultdict

from .bm25 import Match


def rrf_fuse(ranked_lists: list[list[Match]], k: int = 60, limit: int | None = None) -> list[Match]:
    """Reciprocal Rank Fusion over one or more ranked lists (1-based ranks)."""
    if k < 0:
        raise ValueError('RRF constant k must be non-negative')
    if limit is not None and limit < 1:
        raise ValueError('limit must be positive')
    scores: dict[str, float] = defaultdict(float)
    for ranking in ranked_lists:
        for hit in ranking:
            scores[hit.meme_id] += 1.0 / (k + hit.rank)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    if limit is not None:
        ordered = ordered[:limit]
    return [Match(meme_id, rank, score) for rank, (meme_id, score) in enumerate(ordered, 1)]


def _normalize_branch_scores(ranking: list[Match]) -> dict[str, float]:
    if not ranking:
        return {}
    raw_scores = [hit.score for hit in ranking]
    s_min = min(raw_scores)
    s_max = max(raw_scores)
    span = s_max - s_min
    if span == 0.0:
        return {hit.meme_id: 1.0 for hit in ranking}
    return {hit.meme_id: (hit.score - s_min) / span for hit in ranking}


def weighted_minmax_fuse(
    list_a: list[Match],
    list_b: list[Match],
    weight_a: float = 0.5,
    limit: int | None = None,
) -> list[Match]:
    """Weighted sum of per-query min-max normalized scores (absent -> 0, constant branch -> 1)."""
    if not 0.0 <= weight_a <= 1.0:
        raise ValueError('weight_a must be in [0, 1]')
    if limit is not None and limit < 1:
        raise ValueError('limit must be positive')
    norm_a = _normalize_branch_scores(list_a)
    norm_b = _normalize_branch_scores(list_b)
    weight_b = 1.0 - weight_a
    all_ids = set(norm_a) | set(norm_b)
    combined = {
        meme_id: weight_a * norm_a.get(meme_id, 0.0) + weight_b * norm_b.get(meme_id, 0.0)
        for meme_id in all_ids
    }
    ordered = sorted(combined.items(), key=lambda item: (-item[1], item[0]))
    if limit is not None:
        ordered = ordered[:limit]
    return [Match(meme_id, rank, score) for rank, (meme_id, score) in enumerate(ordered, 1)]


def rank_by_score(matches: list[Match], scores: dict[str, float]) -> dict[str, int]:
    """Rank a fixed set by score, preserving its input order on ties."""
    ordered = sorted(matches, key=lambda hit: -scores[hit.meme_id])
    return {hit.meme_id: rank for rank, hit in enumerate(ordered, 1)}


def visual_rank_fuse(
    prefix_matches: list[Match],
    ce_scores: dict[str, float],
    clip_scores: dict[str, float],
    k: int = 60,
    include_visual: bool = True,
) -> list[Match]:
    """Reorder a fixed prefix via 1/(k + r_ce) + 1/(k + r_img), preserving input order on ties."""
    if k < 0:
        raise ValueError('RRF constant k must be non-negative')
    if not prefix_matches:
        return []
    orig_pos = {hit.meme_id: idx for idx, hit in enumerate(prefix_matches)}
    r_ce = rank_by_score(prefix_matches, ce_scores)
    r_img = rank_by_score(prefix_matches, clip_scores) if include_visual else {}

    fused_items = []
    for hit in prefix_matches:
        score = 1.0 / (k + r_ce[hit.meme_id])
        if include_visual:
            score += 1.0 / (k + r_img[hit.meme_id])
        fused_items.append((hit.meme_id, score, orig_pos[hit.meme_id]))

    fused_items.sort(key=lambda item: (-item[1], item[2]))
    return [Match(meme_id, rank, score) for rank, (meme_id, score, _) in enumerate(fused_items, 1)]
