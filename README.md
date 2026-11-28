# Papertrail: Search Engine for Computer Science Papers

A DSA course project that builds a search engine over ~100,000 arXiv computer science papers. *Papertrail* is a play on "paper trail": following a trail of papers to find what you need.

> **Current phase: Phase 1 (lexicon and indexing).**
> This README is updated at the end of each phase. See the [Progress Log](#progress-log) for what changed and when.

## Phase 1 Summary

What Phase 1 delivers:

- **Preprocessing:** lowercasing, LaTeX math removal, tokenisation, stopword removal, Snowball English stemming
- **Lexicon:** every unique stemmed word mapped to a stable integer ID (sorted alphabetically, so IDs are identical across runs)
- **Forward index:** per document, word IDs with frequencies, counted separately for title and abstract
- **Inverted index:** per word ID, the documents containing it with title and abstract frequencies

Lexicon and indexing are done. Everything else (search, ranking, backend) is planned for later phases.

## Project Structure

```
DSA-Project/
├── src/
│   ├── preprocess.py       # tokenising, stopwords, stemming
│   ├── lexicon.py          # builds index/lexicon.json
│   ├── forward_index.py    # builds index/forward_index.txt
│   └── inverted_index.py   # builds index/inverted_index.txt
├── frontend/
│   ├── index.html          # search page
│   ├── add.html            # add-paper page
│   ├── app.js              # UI logic + mock data
│   └── style.css
├── create_sample.py        # extracts a 1,000-paper sample from the full dataset
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/mmalikbese25seecs-afk/DSA-Project.git
cd DSA-Project
pip install -r requirements.txt
```

Requires Python 3 and `snowballstemmer`.

### Dataset

The dataset is not in the repo (git-ignored because of its size). Place it at `data/arxiv_cs_100k.jsonl`. Each line is a JSON record with fields such as `id`, `title`, `abstract`, `categories`, `year`, `update_date` and `n_versions`.

To create a 1,000-paper sample for quick testing, run from the project root:

```bash
mkdir -p data/sample
python create_sample.py
```

## Building the Indexes

Run from the `src/` folder, in this order. Add `sample` to use the sample instead of the full dataset (the inverted index reads the forward index, so it takes no argument).

```bash
cd src
python lexicon.py sample          # 1. lexicon
python forward_index.py sample    # 2. forward index
python inverted_index.py          # 3. inverted index
```

Output goes to `index/` (git-ignored):

| File | Format |
|------|--------|
| `lexicon.json` | `{"word": word_id, ...}` |
| `forward_index.txt` | `doc <id>` TAB `T: wordid:freq, ...` TAB `A: wordid:freq, ...` |
| `inverted_index.txt` | `word_id` TAB `doc_id:title_freq:abstract_freq, ...` |

Documents with no searchable abstract tokens are skipped. Document ID = line number in the dataset, starting from 1.

## Roadmap

- [x] **Phase 1:** lexicon and indexing
- [ ] **Phase 2:** *(to be updated)*
- [ ] **Phase 3:** *(to be updated)*

## Progress Log

| Date | Phase | Update |
|------|-------|--------|
| 28-11-2026 | Phase 1 | Lexicon and indexing completed |

## Team

- Huzaifa Johar
- Muhammad Salman Ali Malik
- Urooj Fatima