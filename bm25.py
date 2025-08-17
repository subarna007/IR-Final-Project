
from __future__ import annotations
import math
from typing import Dict, List, Tuple
from dataprocessing import tokenize, InvertedIndex

class BM25:
    """
    Simple BM25 (Okapi) implementation over our InvertedIndex.
    """
    def __init__(self, index: InvertedIndex, k1: float = 1.5, b: float = 0.75):
        self.index = index
        self.k1 = k1
        self.b = b
        self.avgdl = sum(index.doc_len.values()) / max(1, index.N)

    def score(self, query: str) -> Dict[str, float]:
        q_terms = tokenize(query)
        scores: Dict[str, float] = {}
        for qt in q_terms:
            postings = self.index.get_postings(qt)
            df = self.index.df.get(qt, 0)
            if df == 0:
                continue
            # IDF with +0.5 smoothing
            idf = math.log((self.index.N - df + 0.5) / (df + 0.5) + 1e-12)
            for doc_id, tf in postings.items():
                dl = self.index.doc_len[doc_id]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                s = idf * (tf * (self.k1 + 1) / denom)
                scores[doc_id] = scores.get(doc_id, 0.0) + s
        return scores

    def top_k(self, query: str, k: int = 5) -> List[Tuple[str, float]]:
        scores = self.score(query)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
