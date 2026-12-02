# NLP Day 4 — From Words to Vectors

Bag of Words, TF-IDF weighting, and Cosine Similarity applied to a
5-document Arabic corpus (sports, medicine, education, technology, economics).

## Contents

| File | Description |
|---|---|
| `tfidf_4day.ipynb` | Full pipeline notebook: Normalize → Tokenize → BoW → TF → IDF → TF-IDF → Cosine Similarity → Euclidean Distance |
| `tfidf_4day.py` | Same pipeline as a plain script |
| `corpus_4day.txt` | 5-document Arabic corpus |

## Run

```bash
python3 tfidf_4day.py
```

or open `tfidf_4day.ipynb` in Jupyter and run all cells.

Outputs vocabulary size, top-4 TF-IDF words per document, the full
cosine similarity matrix, and the Euclidean distance matrix.

## Key ideas

- **TF** normalizes word frequency by document length.
- **IDF** penalizes words that appear in many/all documents
  (edge case: a word in *every* document → weight exactly 0).
- **TF-IDF** = TF × IDF → highlights words that characterize a document's topic.
- **Cosine similarity** measures the angle between two vectors
  (independent of document length) — the standard measure for topical similarity.
