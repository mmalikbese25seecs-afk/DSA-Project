# ScholarSearch

ScholarSearch is a DSA course project for searching 100,000 computer science papers from arXiv.

## Run ScholarSearch

Use Python 3.12 and install the packages in `requirements.txt`. Place the arXiv dataset at `data/arxiv_cs_100k.jsonl` and the unzipped 100-dimensional GloVe file at `data/glove.6B.100d.txt`. From the project root, build the full indexes once and start the server.

```bash
python -m pip install -r requirements.txt
python src/lexicon.py
python src/forward_index.py
python src/inverted_index.py
python src/barrels.py
python src/build_metadata.py
python src/semantic_search.py
python -m uvicorn server:app --app-dir src --host 127.0.0.1 --port 8000
```

Open [ScholarSearch](http://127.0.0.1:8000/). On later runs, only the last command is needed. Keep one server worker because the application holds an exclusive lock on its upload file. Rebuild all indexes if the original dataset changes. Leave the dataset, vectors, virtual environment and generated `index/` directory out of Git.

Press Enter to search your text. Click a suggestion or select it with the arrow keys and press Enter to search the completed query. Press Escape to dismiss suggestions. The bookmark button saves a paper to **Saved** in the current browser.

Select a result or press Enter while it has focus to open the paper on its own page. The page shows the title, all authors, categories, paper ID, year, update date, version count and full abstract. Use **Back to results** to return to the search. Both search modes return a `doc_id` for use with `GET /papers/{doc_id}`.

### Search modes

- **Keyword** is the default. Multi-word queries require every distinct word, including common words like “and”, in the title or full abstract. Words can appear in any order and across both fields. The engine checks whole words without regard to case, and a phrase in the title earns a bonus. Single-word queries still use stemming and can match authors. Use `author:Grace Hopper` to search for a name.
- **Semantic** finds related papers by meaning. Try [automobile](http://127.0.0.1:8000/?mode=semantic&q=automobile). The API accepts `GET /search?q=automobile&mode=semantic&page=1` and returns a cosine similarity per result. The total counts up to 100 nearest papers with positive similarity. Results are paginated ten at a time.

Semantic search uses unstemmed tokens with 100-dimensional GloVe vectors. Each title term occurs four times in the paper representation. The weighted mean uses inverse document frequency, so words found in many papers contribute less. The engine subtracts the mean paper vector from each paper and query and divides each vector by its length. The dot product of those unit vectors is their cosine similarity. Unknown words are ignored. Queries with no known words return no results.

The server builds `index/semantic.npz` automatically when GloVe is present and the cache is missing or out of date. Without the GloVe file, keyword search remains available and semantic requests return HTTP 503. Manual, JSON and text uploads use the original corpus weights and are indexed before publication. The server replays `index/new_papers.jsonl` on restart. Papers with no known GloVe terms are only available through keyword search.

Run `python src/hybrid_search.py` for the command-line hybrid search. It combines the keyword and semantic rankings using reciprocal rank fusion. It uses keyword search alone for author queries or if GloVe is unavailable.

### Search performance and caching

Keyword search reads the four frequency and ID columns from the requested binary postings using NumPy. At startup it reads the dataset once to retain normalized title and abstract text in memory. This lets it verify all query words after intersecting the indexed stems, even when the index omitted a stopword. Uploads update the same text lookup. Semantic search finds the top 100 scores before sorting them. Papers with equal similarity keep their dataset order.

The API keeps up to 256 recently used blocks of rankings in memory. Each block contains at most 100 document IDs and scores, enough for ten pages. The key includes the current index, search mode, lowercased query with outer whitespace removed, and block offset. Queries longer than 512 characters bypass this cache. The first search after a restart or successful upload computes a new ranking. Searches already in progress can finish on the previous index.

Run `python -m unittest discover -s tests -v` to check ranking, cache reuse, uploads, and full paper retrieval. The tests use temporary data. To measure request time, compare first and repeat HTTP requests separately. The API's `time_ms` measures server processing before JSON serialization and network transfer.

### Azure deployment

The Azure app uses the Free F1 Linux plan in UAE North, Python 3.12 and one Uvicorn worker. This folder is the release source. The nested Git checkout is separate. Git pushes and local edits do not publish automatically.

For a frontend update, edit the files under `frontend/` beside this README. From this directory in PowerShell, run `./azure/publish.ps1` with a signed-in Azure CLI and Python 3.12. The script packages the frontend, API and startup file, deploys them to the existing app, then checks both search modes. The app may briefly restart. Use `-AzureCli` or `-Python` to supply executable paths.

The release uses the prebuilt semantic index. The corpus and indexes live under `/home/data/papertrail/corpus`. Added papers are stored separately in `/home/data/papertrail/uploads/new_papers.jsonl`. Back up uploads before replacing or deleting the app. The local server still uses the original paths by default.

Public uploads share a limit of 10 requests per minute, with 128 KiB including form data and 10 papers per request. The Azure demo caps additions at 500 papers. The rate window resets on restart. Uploaded records are immediately public and are not moderated.

### Deployment checklist

- Use one Uvicorn process and one app instance for this file-backed upload store. The startup command is `python -m uvicorn server:app --app-dir src --host 0.0.0.0 --port 8000 --workers 1` when the host routes traffic to port 8000.
- Keep `index/` writable and persist `index/new_papers.jsonl` across restarts and releases. Keep a backup of uploads before replacing any deployment files.
- The prepared archive includes the dataset, GloVe and runtime indexes. Install the requirements before startup. If extraction changes source timestamps, run `python src/semantic_search.py` before starting the server to rebuild the semantic cache.
- The public demo accepts unauthenticated uploads. Check the size and rate limits before changing the hosting plan or worker count.
- Check `/search?q=graph`, `/search?q=graph&mode=semantic`, `/autocomplete?prefix=gra` and `/paper.html?doc=2` on the target host.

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

The FastAPI server serves the search interface, autocomplete and document uploads.

## Project Structure

```
DSA-Project/
├── src/
│   ├── preprocess.py       # tokenising, stopwords, stemming, author tokens
│   ├── lexicon.py          # builds index/lexicon.json
│   ├── forward_index.py    # builds index/forward_index.txt
│   ├── inverted_index.py   # builds index/inverted_index.txt
│   ├── barrels.py          # builds and verifies index/barrels/
│   ├── build_metadata.py   # builds dataset_offsets.json and doc_metadata.json
│   ├── search.py           # keyword retrieval and ranking
│   ├── semantic_search.py  # GloVe index and cosine retrieval
│   ├── hybrid_search.py    # combines keyword and semantic rankings in the terminal
│   ├── autocomplete.py     # prefix suggestions
│   ├── add_paper.py        # incremental indexing
│   └── server.py           # FastAPI backend
├── frontend/
│   ├── index.html          # search page
│   ├── paper.html          # full paper details
│   ├── saved.html          # browser-local reading list
│   ├── add.html            # add-paper page
│   ├── app.js              # UI and API requests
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

The commands above assume an activated Python environment.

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
| `dataset_offsets.json` | Byte position and length of each paper in the original dataset |
| `semantic.npz` | GloVe vocabulary, word vectors, IDF weights, center, paper IDs and normalized paper vectors |
| `doc_metadata.json` | Title, authors, categories and a 300-character abstract snippet per paper |

Documents with no searchable abstract tokens are skipped. Document ID = line number in the dataset, starting from 1.

## Roadmap

- [x] **Phase 1:** lexicon and indexing
- [x] **Phase 2:** author indexing and barrel storage
- [x] **Phase 3:** keyword and semantic search, autocomplete and uploads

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
