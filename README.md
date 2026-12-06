# Papertrail: Search Engine for Computer Science Papers

A DSA course project that builds a search engine over ~100,000 arXiv computer science papers. *Papertrail* is a play on "paper trail": following a trail of papers to find what you need.

> **Current phase: Phase 2 (author indexing and barrel storage).**
> This README is updated at the end of each phase. See the [Progress Log](#progress-log) for what changed and when.

## Phase 1 Summary

What Phase 1 delivered:

- **Preprocessing:** lowercasing, LaTeX math removal, tokenisation, stopword removal, Snowball English stemming
- **Lexicon:** every unique stemmed word mapped to a stable integer ID (sorted alphabetically, so IDs are identical across runs)
- **Forward index:** per document, word IDs with frequencies, counted separately for title and abstract
- **Inverted index:** per word ID, the documents containing it with title and abstract frequencies

In Phase 1, only titles and abstracts were indexed. Authors were not part of the index.

## Phase 2 Summary

What Phase 2 adds:

- **Author indexing:** authors were not indexed in Phase 1; they are now part of the whole pipeline, so a search for an author's name can find their papers.
- **Barrels:** the inverted index is now stored in compact binary files for fast lookup by word ID.
- **Document metadata:** full paper records, byte offsets and lightweight search-result metadata with abstract snippets.

### Author indexing

- `preprocess.py` returns an extra `author_tokens` list for each paper. Author names are not stemmed or stopword-filtered, so names stay intact.
- `lexicon.py` adds author tokens to the vocabulary.
- `forward_index.py` writes a third section, `U:` (authors), on each line.
- `inverted_index.py` reads the `U:` section, so a word gets a posting if it appears in the title, abstract or authors.
- Each posting changed from `doc_id:title_freq:abstract_freq` to `doc_id:title_freq:abstract_freq:author_freq`.

### Barrels

`barrels.py` converts the text inverted index into binary barrel files, so a word's postings can be read directly instead of scanning a large text file.

- Postings are spread across **16 barrels** (`barrel_00.bin` to `barrel_15.bin`). A word ID maps to a barrel by its position in the vocabulary.
- Each posting is stored in **10 bytes** (`<IHHH`): document ID (4 bytes), then title, abstract and author frequencies (2 bytes each).
- `offsets.json` records where each word's postings start, and the `BarrelReader` class uses it to fetch the postings for any word ID.
- `python barrels.py verify` checks every posting list in the barrels against the original `inverted_index.txt`.

### Document metadata

`build_metadata.py` produces the files needed to show search results (title, authors, categories and a 300-character abstract snippet) and to fetch a full paper by byte offset.

> **Note:** the forward index and posting formats changed in Phase 2, so any index built before the author update must be deleted and rebuilt. Old files will fail with "Invalid posting format".

Search, ranking and the backend are planned for later phases.

## Project Structure

```
DSA-Project/
├── src/
│   ├── preprocess.py       # tokenising, stopwords, stemming, author tokens
│   ├── lexicon.py          # builds index/lexicon.json
│   ├── forward_index.py    # builds index/forward_index.txt
│   ├── inverted_index.py   # builds index/inverted_index.txt
│   ├── barrels.py          # builds and verifies index/barrels/
│   └── build_metadata.py   # builds documents.jsonl, doc_offsets.json, doc_metadata.json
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

The dataset is not in the repo (git-ignored because of its size). Place it at `data/arxiv_cs_100k.jsonl`. Each line is a JSON record with fields such as `id`, `title`, `authors`, `abstract`, `categories`, `year`, `update_date` and `n_versions`.

To create a 1,000-paper sample for quick testing, run from the project root:

```bash
mkdir -p data/sample
python create_sample.py
```

## Building the Indexes

Run from the `src/` folder, in this order. Add `sample` to `lexicon.py` and `forward_index.py` to use the sample instead of the full dataset (later steps read the files produced before them, so they take no argument).

```bash
cd src
python lexicon.py sample          # 1. lexicon
python forward_index.py sample    # 2. forward index
python inverted_index.py          # 3. inverted index
python barrels.py                 # 4. binary barrels
python barrels.py verify          # 5. (optional) verify barrels against the inverted index
python build_metadata.py          # 6. document metadata (always uses the full dataset)
```

`build_metadata.py` has no sample mode. If you built the other indexes from the sample, its final document-count check will report a mismatch; this is expected.

Output goes to `index/` (git-ignored):

| File | Format |
|------|--------|
| `lexicon.json` | `{"word": word_id, ...}` |
| `forward_index.txt` | `doc <id>` TAB `T: wordid:freq, ...` TAB `A: wordid:freq, ...` TAB `U: wordid:freq, ...` |
| `inverted_index.txt` | `word_id` TAB `doc_id:title_freq:abstract_freq:author_freq, ...` |
| `barrels/barrel_00.bin` ... `barrel_15.bin` | Binary postings, 10 bytes each (`<IHHH`) |
| `barrels/offsets.json` | Position of each word's postings within its barrel |
| `documents.jsonl` | Full paper records, one per line |
| `doc_offsets.json` | Byte position and length of each paper in `documents.jsonl` |
| `doc_metadata.json` | Title, authors, categories and a 300-character abstract snippet per paper |

Documents with no searchable abstract tokens are skipped. Document ID = line number in the dataset, starting from 1.

## Roadmap

- [x] **Phase 1:** lexicon and indexing
- [x] **Phase 2:** author indexing and barrel storage
- [ ] **Phase 3:** *(to be updated)*

## Progress Log

| Date | Phase | Update |
|------|-------|--------|
| 28-11-2026 | Phase 1 | Lexicon and indexing completed |
| 01-12-2026 | Phase 2 | Binary barrel storage for the inverted index added |
| 06-12-2026 | Phase 2 | Author names added to the indexing pipeline; postings now carry author frequency |
| 06-12-2026 | Phase 2 | Document metadata builder added |

## Team

- Huzaifa Johar
- Muhammad Salman Ali Malik
- Urooj Fatima