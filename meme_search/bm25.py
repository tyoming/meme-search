import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from .formats import RUN_FIELDS, write_tsv


TOKEN = re.compile(r'[^\W_]+')


def tokenize(text):
    return TOKEN.findall(text.lower())


@dataclass(frozen=True)
class Match:
    meme_id: str
    rank: int
    score: float


class BM25:
    def __init__(self, documents, k1=1.2, b=0.75):
        if not math.isfinite(k1) or k1 <= 0 or not 0 <= b <= 1:
            raise ValueError('BM25 expects finite k1 > 0 and 0 <= b <= 1')

        self.k1 = k1
        self.b = b
        self.lengths = {}
        self.postings = defaultdict(list)
        for meme_id, document in documents.items():
            tokens = tokenize(document.text)
            self.lengths[meme_id] = len(tokens)
            for token, frequency in Counter(tokens).items():
                self.postings[token].append((meme_id, frequency))

        count = len(self.lengths)
        self.average_length = sum(self.lengths.values()) / count if count else 0.0
        self.idf = {
            token: math.log1p((count - len(posting) + 0.5) / (len(posting) + 0.5))
            for token, posting in self.postings.items()
        }

    def search(self, query, limit=10):
        if limit < 1:
            raise ValueError('search limit must be positive')
        scores = defaultdict(float)
        for token in sorted(set(tokenize(query))):
            for meme_id, frequency in self.postings.get(token, ()):
                length_ratio = self.lengths[meme_id] / self.average_length
                denominator = frequency + self.k1 * (1 - self.b + self.b * length_ratio)
                scores[meme_id] += self.idf[token] * frequency * (self.k1 + 1) / denominator

        ordered = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
        return [
            Match(meme_id, rank, score)
            for rank, (meme_id, score) in enumerate(ordered[:limit], 1)
        ]

    def write_run(self, path, queries, limit=50):
        rows = (
            ('bm25', query.query_id, hit.meme_id, hit.rank, hit.score)
            for query in queries.values()
            for hit in self.search(query.query, limit)
        )
        write_tsv(path, RUN_FIELDS, rows)
