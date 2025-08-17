
from __future__ import annotations
from typing import List, Set, Dict

def precision_at_k(retrieved: List[str], relevant: Set[str], k: int = 5) -> float:
    if k <= 0:
        return 0.0
    topk = retrieved[:k]
    hits = sum(1 for d in topk if d in relevant)
    return hits / k

def recall_at_k(retrieved: List[str], relevant: Set[str], k: int = 5) -> float:
    if not relevant:
        return 0.0
    topk = retrieved[:k]
    hits = sum(1 for d in topk if d in relevant)
    return hits / len(relevant)

def f1_at_k(retrieved: List[str], relevant: Set[str], k: int = 5) -> float:
    p = precision_at_k(retrieved, relevant, k)
    r = recall_at_k(retrieved, relevant, k)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)
