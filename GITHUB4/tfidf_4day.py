"""
NLP Day 4 — From Words to Vectors
Bag of Words -> TF-IDF -> Cosine Similarity -> Euclidean Distance (optional)
"""

import re
import math
from collections import Counter

CORPUS_PATH = "corpus_4day.txt"


# ---------------------------------------------------------------------------
# 1. Load & split documents
# ---------------------------------------------------------------------------
def load_corpus(path: str):
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    parts = re.split(r"###\s*\S+\s*\d+\s*\|\s*", raw)
    docs = [p.strip() for p in parts if p.strip()]
    titles = re.findall(r"###\s*\S+\s*\d+\s*\|\s*(\S+)", raw)
    return titles, docs


# ---------------------------------------------------------------------------
# 2. Normalization, tokenization, stop-word filtering
# ---------------------------------------------------------------------------
STOP = {
    "من", "في", "على", "الى", "عن", "مع", "هذا", "هذه", "ذلك", "التي", "الذي",
    "و", "ثم", "او", "ال", "لم", "لن", "كان", "كل", "بعض", "غير", "ما", "لكن",
    "ان", "قد", "هو", "هي", "علي", "الي",
}


def normalize(text: str) -> str:
    text = re.sub(r"[\u064B-\u0652]", "", text)      # strip diacritics
    text = re.sub(r"\u0640", "", text)                # strip tatweel
    text = re.sub(r"[\u0623\u0625\u0622]", "\u0627", text)  # unify alif forms
    text = re.sub(r"\u064A\b", "\u0649", text)         # word-final ya -> alif maqsura
    return text


def tokenize(doc: str):
    toks = re.findall(r"[\u0621-\u064A]+", normalize(doc))
    return [t for t in toks if t not in STOP]


# ---------------------------------------------------------------------------
# 3. Bag of Words
# ---------------------------------------------------------------------------
def build_bow(tokenized):
    vocab = sorted({w for toks in tokenized for w in toks})
    index = {w: i for i, w in enumerate(vocab)}
    bow = []
    for toks in tokenized:
        vec = [0] * len(vocab)
        for w, c in Counter(toks).items():
            vec[index[w]] = c
        bow.append(vec)
    return vocab, bow


# ---------------------------------------------------------------------------
# 4. TF (Equation 1)
# ---------------------------------------------------------------------------
def term_frequency(term: str, tokens: list) -> float:
    if not tokens:
        return 0.0
    return tokens.count(term) / len(tokens)


# ---------------------------------------------------------------------------
# 5. IDF (Equation 2)
# ---------------------------------------------------------------------------
def build_doc_freq(tokenized):
    doc_freq = Counter()
    for toks in tokenized:
        for w in set(toks):
            doc_freq[w] += 1
    return doc_freq


def inverse_doc_frequency(term: str, doc_freq: Counter, n_docs: int) -> float:
    if doc_freq[term] == 0:
        return 0.0
    return math.log(n_docs / doc_freq[term])


# ---------------------------------------------------------------------------
# 6. TF-IDF (Equation 3)
# ---------------------------------------------------------------------------
def tfidf(term: str, tokens: list, doc_freq: Counter, n_docs: int) -> float:
    return term_frequency(term, tokens) * inverse_doc_frequency(term, doc_freq, n_docs)


def tfidf_vector(tokens: list, doc_freq: Counter, n_docs: int) -> dict:
    counts = Counter(tokens)
    return {w: tfidf(w, tokens, doc_freq, n_docs) for w in counts}


# ---------------------------------------------------------------------------
# 7. Cosine Similarity (Equation 4)
# ---------------------------------------------------------------------------
def cosine_similarity(vec_a: dict, vec_b: dict) -> float:
    shared = set(vec_a) & set(vec_b)
    dot = sum(vec_a[w] * vec_b[w] for w in shared)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# ---------------------------------------------------------------------------
# 8. Euclidean Distance (Equation 5, optional)
# ---------------------------------------------------------------------------
def euclidean_distance(vec_a: dict, vec_b: dict) -> float:
    keys = set(vec_a) | set(vec_b)
    return math.sqrt(sum((vec_a.get(k, 0.0) - vec_b.get(k, 0.0)) ** 2 for k in keys))


# ---------------------------------------------------------------------------
# 9. Vector normalization
# ---------------------------------------------------------------------------
def normalize_vector(vec: dict) -> dict:
    norm = math.sqrt(sum(v * v for v in vec.values()))
    if norm == 0:
        return {k: 0.0 for k in vec}
    return {k: v / norm for k, v in vec.items()}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    titles, docs = load_corpus(CORPUS_PATH)
    n_docs = len(docs)
    print("Number of documents:", n_docs)
    print("Titles:", titles)

    tokenized = [tokenize(d) for d in docs]
    for t, toks in zip(titles, tokenized):
        print(f"{t} -> {len(toks)} content words")

    vocab, bow = build_bow(tokenized)
    print("\nVocabulary size:", len(vocab))

    doc_freq = build_doc_freq(tokenized)

    print("\ndf/idf examples:")
    for term in ["الطبيب", "البيانات", "التحليل"]:
        print(f"  {term}: df={doc_freq[term]}, idf={round(inverse_doc_frequency(term, doc_freq, n_docs), 4)}")

    vectors = [tfidf_vector(toks, doc_freq, n_docs) for toks in tokenized]
    print("\nTop-4 TF-IDF words per document:")
    for title, vec in zip(titles, vectors):
        top = sorted(vec.items(), key=lambda x: -x[1])[:4]
        print(f"  {title}: {[(w, round(s, 4)) for w, s in top]}")

    print("\nFull cosine similarity matrix:")
    header = "        " + " ".join(f"{t:>10}" for t in titles)
    print(header)
    for i, ti in enumerate(titles):
        row = [f"{cosine_similarity(vectors[i], vectors[j]):.2f}" for j in range(n_docs)]
        print(f"{ti:>8} " + " ".join(f"{v:>10}" for v in row))

    print("\nEuclidean distance matrix:")
    print(header)
    for i, ti in enumerate(titles):
        row = [f"{euclidean_distance(vectors[i], vectors[j]):.4f}" for j in range(n_docs)]
        print(f"{ti:>8} " + " ".join(f"{v:>10}" for v in row))

    normalized = [normalize_vector(v) for v in vectors]
    cos_before = cosine_similarity(vectors[0], vectors[1])
    cos_after = sum(normalized[0][w] * normalized[1][w] for w in set(normalized[0]) & set(normalized[1]))
    print(f"\nNormalization sanity check: {round(cos_before, 6)} == {round(cos_after, 6)}")


if __name__ == "__main__":
    main()
