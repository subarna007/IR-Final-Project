
# BBC Tech IR (Boolean & BM25) — Streamlit

This is a small Information Retrieval demo app for the BBC tech dataset (40 `.txt` files). It implements:

- **Boolean retrieval** with `AND`, `OR`, `NOT`, and parentheses.
- **BM25 ranking** (Okapi) implemented from scratch.
- A **Streamlit** UI that shows the **top-K** results from both models and gives **links** to open each document inside the app.

## Project layout

```
.
├─ bm25.py
├─ dataprocessing.py
├─ evaluation.py
├─ languagemodel.py
├─ main.py
└─ requirements.txt
```

## How to run

1. Put your dataset files in a folder, e.g. `bbc_tech/`, alongside `main.py`. For example:

```
bbc_tech/
├─ Saving Apple Mac Creator Dies.txt
├─ argonaut_games_revival.txt
├─ ...
└─ Xbox 2 Unveiling.txt
```

2. Create a virtual environment (recommended), install dependencies, and run the app:

```bash
pip install -r requirements.txt
streamlit run main.py
```

3. In the sidebar, set the dataset folder path if different from `bbc_tech`. Enter a query and hit **Search**.

### Boolean query examples

- `microsoft AND search`
- `microsoft AND (search OR engine)`
- `sony OR nintendo`
- `NOT piracy`
- `(mobile OR phone) AND chip`

### Notes

- Boolean results are **ranked by coordination level** (number of matched query terms) to make them comparable to BM25.
- BM25 parameters (`k1`, `b`) are adjustable in the sidebar.
- Document links are relative (`?doc=...`) and will open the selected file inside the same app session.
