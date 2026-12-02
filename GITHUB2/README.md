# Arabic NLP Preprocessing — Day 2

A hands-on exercise in classical (regex-based) Arabic text preprocessing, built while learning NLP fundamentals: normalization, tokenization, stopword removal, naive stemming, and basic corpus statistics (Type-Token Ratio, Zipf's law, bigrams).

## Acknowledgments

This exercise was assigned by my mentor, **Ammar Elbedweihy**, as part of an ongoing NLP training program. Thank you for the guidance and the well-designed practice material!

## What's inside

| File | Description |
|---|---|
| `arabic_nlp_preprocessing.ipynb` | The main notebook — full preprocessing pipeline with explanations |
| `nlp_day2_arabic_sample.txt` | Sample Arabic text used as the corpus for this exercise |

## Pipeline

1. **Load** the raw Arabic text
2. **Normalize** — collapse whitespace, unify Alef/Ya forms, strip diacritics and tatweel
3. **Split into sentences** and strip punctuation
4. **Tokenize** into individual words (Arabic Unicode range only)
5. **Remove stopwords**
6. **Naive stemming** — rule-based prefix/suffix stripping
7. **Corpus statistics** — Type-Token Ratio and Zipf's law, before vs. after normalization
8. **Bigram analysis** — most common word pairs, before vs. after filtering

## Key takeaways

- Normalizing Alef/Ya forms and diacritics slightly *lowers* the Type-Token Ratio — a sign that some of the raw text's apparent "diversity" was just different surface spellings of the same words, not genuinely different vocabulary.
- The naive rule-based stemmer is a useful baseline, but it's easy to see where it under- or over-stems compared to a real morphological analyzer — worth comparing against a specialized Arabic NLP tool.
- Simple frequency counts (top words, top bigrams) can already hint at a text's topic — here, unsurprisingly, they point to natural language processing and AI.

## Requirements

- Python 3.9+
- Standard library only (`re`, `collections`) — no external dependencies

## Running it

```bash
git clone <this-repo-url>
cd <this-repo>
jupyter notebook arabic_nlp_preprocessing.ipynb
```
