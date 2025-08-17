
from __future__ import annotations
import os
import re
from collections import defaultdict
from typing import Dict, List, Tuple, Iterable, Set

# Basic text processing

_DEFAULT_STOPWORDS = {
    "a","an","and","are","as","at","be","but","by","for","if","in","into","is","it",
    "no","not","of","on","or","such","that","the","their","then","there","these",
    "they","this","to","was","will","with","from","were","been","has","had","have","you",
    "your","we","our","us","he","she","his","her","its","them","those","who","whom","what","which",
    "about","after","again","against","all","am","any","because","before","being","between",
    "both","down","during","each","few","further","here","hers","him","himself","herself","how",
    "i","me","my","myself","more","most","other","out","over","own","same","some","such","than","too","under","up","very","yours"
}

TOKEN_RE = re.compile(r"[A-Za-z0-9]+")

def tokenize(text: str, stopwords: Set[str] | None = None) -> List[str]:
    stop = _DEFAULT_STOPWORDS if stopwords is None else stopwords
    terms = [t.lower() for t in TOKEN_RE.findall(text)]
    return [t for t in terms if t not in stop]

# Dataset loading

def load_bbc_dataset(folder: str) -> Dict[str, str]:
    """
    Loads all .txt files in the given folder.
    Returns {doc_id (filename): text}
    """
    docs = {}
    for name in sorted(os.listdir(folder)):
        if name.lower().endswith(".txt"):
            path = os.path.join(folder, name)
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                docs[name] = f.read()
    if not docs:
        raise FileNotFoundError(f"No .txt files found in {folder!r}.")
    return docs


# Inverted index

class InvertedIndex:
    def __init__(self):
        # postings: term -> dict(doc_id -> term frequency)
        self.postings: Dict[str, Dict[str, int]] = defaultdict(dict)
        self.doc_len: Dict[str, int] = {}
        self.N: int = 0
        self.df: Dict[str, int] = {}

    def build(self, docs: Dict[str, str]) -> None:
        for doc_id, text in docs.items():
            terms = tokenize(text)
            self.doc_len[doc_id] = len(terms)
            tf = defaultdict(int)
            for t in terms:
                tf[t] += 1
            for t, c in tf.items():
                self.postings[t][doc_id] = c
            self.N += 1
        self.df = {t: len(docs_tf) for t, docs_tf in self.postings.items()}

    def get_postings(self, term: str) -> Dict[str, int]:
        return self.postings.get(term, {})

    def vocab(self) -> Iterable[str]:
        return self.postings.keys()

    def __len__(self) -> int:
        return len(self.postings)
