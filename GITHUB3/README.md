# Arabic NLP Text Analysis

A small NLP pipeline for Arabic text, built as a hands-on exploration of
classic (pre-neural) text processing techniques: normalization, tokenization,
n-gram frequency analysis, rule-based stemming, smoothing, and perplexity —
with a few visualizations along the way.

## What it does

1. **Load** a raw Arabic text corpus from a `.txt` file.
2. **Normalize & tokenize** — strip diacritics/tatweel, unify alif/ya forms,
   extract Arabic-letter tokens, remove stopwords.
3. **N-gram analysis** — build unigrams through 4-grams and inspect the most
   frequent ones, including a look at how sparsity grows with `n`.
4. **Bigram comparison** — top bigrams before vs. after stopword removal.
5. **Light stemming** — a custom rule-based prefix/suffix stripper, traced
   on real words from the corpus.
6. **Smoothing & perplexity** — add-alpha smoothed bigram probabilities and
   a perplexity helper.
7. **Visualizations** — bar charts of top n-grams, a sparsity plot, and a
   morphology tree diagram for one example word.
8. **Stemmer comparison** — the custom stemmer vs. NLTK's `SnowballStemmer`.

## Setup

```bash
pip install -r requirements.txt
```

Place your Arabic corpus as a plain-text file named
`nlp_day3_arabic_sample.txt` in the same directory as the notebook (or edit
the filename in the "Load Corpus" cell to point at your own file).

Then open `Arabic_NLP_Analysis.ipynb` and run the cells top to bottom.

## Output

Running the notebook produces a few PNG charts in the working directory:

- `01_unigrams.png`, `02_bigrams.png`, `03_trigrams.png` — top-10 n-grams
- `04_unique_counts.png` — unique n-grams vs. `n` (sparsity)
- `06_morphology_tree.png` — example word decomposition

## Requirements

- Python 3.9+
- See `requirements.txt` for packages (matplotlib, arabic-reshaper,
  python-bidi, nltk)

## Acknowledgments

This assignment was given by my mentor, **Ammar Elbedweihy**.
