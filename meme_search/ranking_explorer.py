"""Build the candidate table for the Final retrieval pipeline."""
from .fusion import rank_by_score, rrf_fuse


RETRIEVAL_STAGES = ('bm25', 'dense_ivf', 'clip_image')


def candidate_rows(trace, rrf_k):
    stages = trace.stages
    fused = stages.get('fused', ())
    ce_scores = trace.diagnostics.get('rerank', {}).get('prefix_scores', {})
    clip_scores = trace.diagnostics.get('visual_prefix_clip_scores', {})
    final = stages.get('visual_reranked', stages.get('reranked', ()))
    rankings = {
        name: {hit.meme_id: hit.rank for hit in stages.get(name, ())}
        for name in RETRIEVAL_STAGES
    }
    rankings['reranked'] = {
        hit.meme_id: hit.rank for hit in stages.get('reranked', ()) if hit.meme_id in ce_scores
    }
    rankings['clip_reranked'] = rank_by_score(
        [hit for hit in fused if hit.meme_id in clip_scores], clip_scores
    )
    rankings['final_rrf'] = {hit.meme_id: hit.rank for hit in final if hit.meme_id in ce_scores}
    union = rrf_fuse([stages.get(name, ()) for name in RETRIEVAL_STAGES], k=rrf_k)
    ordered = []
    for hit in union:
        meme_id = hit.meme_id
        ranks = {name: ranks_by_id.get(meme_id) for name, ranks_by_id in rankings.items()}
        ranks['fused'] = hit.rank
        final_rank = ranks['final_rrf']
        key = (0, final_rank) if final_rank is not None else (1, hit.rank)
        ordered.append((key, {'meme_id': meme_id, 'ranks': ranks, 'rerank_scored': meme_id in ce_scores}))
    ordered.sort(key=lambda item: item[0])
    return [row for _, row in ordered]
