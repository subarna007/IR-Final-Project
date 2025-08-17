
from __future__ import annotations
from typing import Dict, Set, List
from dataprocessing import tokenize, InvertedIndex

# Boolean retrieval with AND, OR, NOT; left-associative; supports parentheses.

_OPERATORS = {"AND": 2, "OR": 1, "NOT": 3}  # precedence (higher = tighter)

def _to_rpn(tokens: List[str]) -> List[str]:
    output: List[str] = []
    stack: List[str] = []
    for tok in tokens:
        if tok == "(":
            stack.append(tok)
        elif tok == ")":
            while stack and stack[-1] != "(":
                output.append(stack.pop())
            if stack and stack[-1] == "(":
                stack.pop()
        elif tok.upper() in _OPERATORS:
            op = tok.upper()
            while stack and stack[-1].upper() in _OPERATORS and _OPERATORS[stack[-1].upper()] >= _OPERATORS[op]:
                output.append(stack.pop())
            stack.append(op)
        else:
            output.append(tok)  # term
    while stack:
        output.append(stack.pop())
    return output

def _eval_rpn(rpn: List[str], index: InvertedIndex) -> Set[str]:
    stack: List[Set[str]] = []
    universe: Set[str] = set(index.doc_len.keys())
    for tok in rpn:
        u = tok.upper()
        if u == "AND":
            b = stack.pop(); a = stack.pop()
            stack.append(a & b)
        elif u == "OR":
            b = stack.pop(); a = stack.pop()
            stack.append(a | b)
        elif u == "NOT":
            a = stack.pop()
            stack.append(universe - a)
        else:
            postings = index.get_postings(tok)
            stack.append(set(postings.keys()))
    return stack[-1] if stack else set()

def boolean_retrieve(query: str, index: InvertedIndex) -> List[str]:
    # Split by spaces and parentheses/operators
    raw = query.replace("(", " ( ").replace(")", " ) ").split()
    tokens = []
    for t in raw:
        u = t.upper()
        if u in {"AND","OR","NOT","(",")"}:
            tokens.append(u)
        else:
            tokens.append(t.lower())
    rpn = _to_rpn(tokens)
    result_set = _eval_rpn(rpn, index)

    # Ranking boolean results by number of matched query terms 
    q_terms = [t for t in tokens if t not in {"AND","OR","NOT","(",")"}]
    term_set = set(q_terms)
    scores = []
    for doc_id in result_set:
        count = 0
        for t in term_set:
            if doc_id in index.get_postings(t):
                count += 1
        scores.append((doc_id, float(count)))
    scores.sort(key=lambda x: (x[1], x[0]), reverse=True)
    return [doc for doc, _ in scores]
