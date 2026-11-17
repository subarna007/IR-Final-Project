# BBC tech search engine: Boolean retrieval and BM25

A small search engine over 40 BBC technology news articles, built for an Information Retrieval course. The indexing, Boolean query parser and BM25 ranking are implemented from scratch in Python; Streamlit is used only for the interface.

## What is implemented

| File | Contents |
|---|---|
| `dataprocessing.py` | Tokeniser (lower-casing, alphanumeric tokens, stop-word removal), dataset loader and an inverted index with document frequencies and document lengths |
| `languagemodel.py` | Boolean retrieval with `AND`, `OR`, `NOT` and parentheses, parsed with the shunting-yard algorithm into reverse Polish notation |
| `bm25.py` | Okapi BM25 ranking with adjustable `k1` and `b` |
| `evaluation.py` | Precision@k, recall@k and F1@k for judging result lists against relevance labels |
| `main.py` | Streamlit app showing the top-k results of both models side by side, with links to open each article |

### BM25 scoring

For a query with terms *q* and a document *d*:

score(d, q) = Σ IDF(t) · tf(t, d) · (k1 + 1) / (tf(t, d) + k1 · (1 − b + b · |d| / avgdl))

with IDF(t) = log((N − df(t) + 0.5) / (df(t) + 0.5)), where *N* is the number of documents, *|d|* the document length and *avgdl* the average length. The defaults are k1 = 1.5 and b = 0.75.

Boolean results are unranked by nature, so the app orders them by coordination level (the number of query terms a document contains) to make them comparable with BM25.

## Run

```bash
pip install -r requirements.txt
streamlit run main.py
```

The articles are in `bbc_tech/`. Enter a query in the app and press **Search**.

### Example queries

- `microsoft AND search`
- `microsoft AND (search OR engine)`
- `sony OR nintendo`
- `NOT piracy`
- `(mobile OR phone) AND chip`

## Possible extensions

- Build a small set of relevance judgements for a few queries and report precision@5 for both models with `evaluation.py`.
- Add stemming and phrase queries.
- Compare BM25 with a query-likelihood language model with Dirichlet smoothing.
