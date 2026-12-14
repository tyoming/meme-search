"""Build the candidate table for the Final retrieval pipeline."""
from .fusion import rrf_fuse


def candidate_rows(trace, rrf_k):
    stages = trace.stages
    rankings = {
        name: {hit.meme_id: hit.rank for hit in stages.get(name, ())}
        for name in ('bm25', 'dense_ivf', 'fused', 'reranked')
    }
    final_ids = {hit.meme_id for hit in trace.matches}
    scored_ids = trace.diagnostics.get('rerank', {}).get('prefix_scores', {})
    union = rrf_fuse([stages.get('bm25', ()), stages.get('dense_ivf', ())], k=rrf_k)
    ordered = []
    for hit in union:
        meme_id = hit.meme_id
        ranks = {name: ranks_by_id.get(meme_id) for name, ranks_by_id in rankings.items()}
        scored = meme_id in scored_ids
        if meme_id in final_ids:
            key = (0, ranks['reranked'])
        elif scored:
            key = (1, ranks['reranked'])
        elif ranks['fused'] is not None:
            key = (2, ranks['fused'])
        else:
            key = (3, hit.rank)
        ordered.append((key, {'meme_id': meme_id, 'ranks': ranks, 'rerank_scored': scored}))
    ordered.sort(key=lambda item: item[0])
    return [row for _, row in ordered]
