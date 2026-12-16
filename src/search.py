# importing files and libraries
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

# importing preprocess to tokenize and normalize query and metadata text
from preprocess import preprocess, tokenize
# importing BarrelReader to read postings from barrels
from barrels import BarrelReader
from build_metadata import DOC_OFFSETS, METADATA, load_content, read_paper


# ---------- File paths -----------
BASE = Path(__file__).parent.parent
INDEX_DIR = BASE / "index"

LEXICON = INDEX_DIR / "lexicon.json"


# ---------- Ranking weights ----------
# giving more weight to title matches than abstract matches
TITLE_WEIGHT = 3.0
ABSTRACT_WEIGHT = 2.0
AUTHOR_WEIGHT = 1.0


# giving small ranking boost to recent papers and papers with more versions
RECENCY_WEIGHT = 0.3
VERSION_WEIGHT = 0.15
# BM25 parameters that will be used to calculate the term frequency
BM25_K1 = 1.5
TITLE_B = 0.75
ABSTRACT_B = 0.75
AUTHOR_B = 0.75
PHRASE_BOOST = 1.5

# ---------- Utility functions ----------
# function to load JSON files
def load_json(path):
    """Load a JSON file."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)

# split author names 
def split_authors(text):
    """Split author names and remove parenthetical affiliations."""
    text = re.sub(r"\([^)]*\)", "", text)

    return [
        part.strip()
        for part in re.split(r",|\s+and\s+", text)
        if part.strip()
    ]
# to trim authors
def format_authors(authors, limit=3):
    """Return a short author preview and the total author count."""
    author_list = split_authors(authors)

    preview = ", ".join(author_list[:limit])

    if len(author_list) > limit:
        preview += ", ..."

    return preview, len(author_list)

def bm25_tf(freq, k1=BM25_K1):
    """Apply BM25 saturation after field-length normalization."""
    if np.isscalar(freq) and freq <= 0:
        return 0.0

    return (freq * (k1 + 1)) / (freq + k1)

# to check if the query tokens appear consecutively in the title
# if they do then they will receive a small ranking boost
def contains_phrase(title_tokens, query_tokens):
    """Check whether query tokens appear consecutively in the title."""
    size = len(query_tokens)

    if size == 0 or size > len(title_tokens):
        return False

    for i in range(len(title_tokens) - size + 1):
        if title_tokens[i:i + size] == query_tokens:
            return True

    return False

# converts metadata values to numbers safely and  returning a default value if conversion fails
def safe_number(value, default=0):
    """Convert metadata values to numbers safely."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class SearchEngine:

    def __init__(self):
        # loads the word-to-ID mapping
        self.lexicon = load_json(LEXICON)

        # converts document IDs from JSON string keys to integers
        self.metadata = {
            int(k): v for k, v in load_json(METADATA).items()
        }
        # Older indexes stored the full author text but omitted its token count.
        for paper in self.metadata.values():
            if "author_len" not in paper:
                paper["author_len"] = len(preprocess(paper.get("authors"), is_name=True))

        self.content = load_content(self.metadata)
        self.doc_offsets = {
            int(k): v for k, v in load_json(DOC_OFFSETS).items()
        }

        # reader loads posting lists directly from binary barrels
        self.reader = BarrelReader()
        self.added_documents = {}
        self.semantic = None
        self.refresh_ranking_stats()

    def refresh_ranking_stats(self):
        """Recompute corpus statistics on startup and after each upload batch."""
        self.num_docs = len(self.metadata)

        # calculate metadata boosts once instead of during every query
        self.boost = self._build_boosts()
        self.title_norm = self._field_norm("title_len", TITLE_B)
        self.abstract_norm = self._field_norm("abstract_len", ABSTRACT_B)
        self.author_norm = self._field_norm("author_len", AUTHOR_B)

    def _field_norm(self, key, b):
        """Precompute BM25 denominators by document ID, excluding gaps from the mean."""
        lengths = np.full(len(self.boost), np.nan)
        for doc_id, paper in self.metadata.items():
            if key in paper:
                lengths[doc_id] = paper[key]

        known = np.isfinite(lengths)
        norms = np.ones_like(lengths)
        if known.any():
            average = lengths[known].mean()
            if average > 0:
                norms[known] = 1 - b + b * lengths[known] / average
        return norms

    # ---------- Metadata boosts ----------
    # calculates recency and version boosts for every document
    def _build_boosts(self):
        """Precompute recency and version boosts for every document."""

        years = [
            safe_number(m.get("year"))
            for m in self.metadata.values()
            if m.get("year")
        ]
        # if there are no years set lo and hi to 0 to avoid division by zero
        lo = min(years) if years else 0
        hi = max(years) if years else 0

        # Document IDs are line numbers. Leave room for skipped lines.
        boost = np.ones(max(self.metadata, default=0) + 1)

        for doc_id, metadata in self.metadata.items():

            year = safe_number(metadata.get("year"))

            # normalize publication year between 0 and 1
            if hi > lo and year:
                recency = (year - lo) / (hi - lo)
            else:
                recency = 0.0

            # give papers with more versions a limited boost
            versions = safe_number(metadata.get("n_versions"), 1)
            versions = max(versions, 1)

            version_score = min(
                math.log(1 + versions) / math.log(11),
                1.0
            )

            boost[doc_id] = (
                1
                + RECENCY_WEIGHT * recency
                + VERSION_WEIGHT * version_score
            )

        return boost

    # ---------- Posting list access ----------
    # to read postings from barrels and cache them for the duration of a query
    def postings(self, word_id, cache):
        """Read each word's posting list only once per query."""

        if word_id not in cache:
            cache[word_id] = self.reader.get_columns(word_id)

        return cache[word_id]

    # ---------- Author search ----------
    # 
    def author_tier(self, doc_id, query_set):
        """
        Return the author-match level:
        2 = exact author-name match
        1 = partial author-name match
        0 = no author-name match
        """

        authors = self.metadata.get(doc_id, {}).get("authors", "")

        for name in split_authors(authors):

            tokens = set(preprocess(name, is_name=True))

            if tokens == query_set:
                return 2

            if query_set <= tokens:
                return 1

        return 0

    def author_docs(self, text, cache):
        """Find documents whose author names match all query tokens."""

        query_set = set(preprocess(text, is_name=True))

        if not query_set:
            return {}

        # Get candidate documents from author posting lists.
        # This also supports normal single-word searches.
        candidates = None

        for token in query_set:

            word_id = self.lexicon.get(token)

            if word_id is None:
                return {}

            ids, _, _, freq = self.postings(word_id, cache)
            docs = set(ids[freq > 0].tolist())

            # Intersect the lists so every query token is present.
            candidates = (
                docs if candidates is None
                else candidates & docs
            )

            if not candidates:
                return {}

        # Confirm that all tokens belong to the same author name.
        result = {}

        for doc_id in candidates:

            tier = self.author_tier(doc_id, query_set)

            if tier:
                result[doc_id] = tier

        return result

    # ---------- Main search ----------

    def rank(self, query, offset, limit, page_size=None):
        """Rank matches independently of the requested page or block size."""
        text = query.strip()
        forced = text.lower().startswith("author:")
        if forced:
            text = text[7:].strip()

        cache = {}
        raw_words = tokenize(text)
        multi_word = not forced and len(raw_words) > 1
        authors = {} if multi_word else self.author_docs(text, cache)
        if forced and not authors:
            return 0, []

        # Score each stem once. Keep the original sequence for the title bonus.
        words = (sorted(set(preprocess(text, is_name=True))) if forced
                 else list(dict.fromkeys(preprocess(text))))
        word_ids = [self.lexicon[word] for word in words if word in self.lexicon]
        if multi_word and len(word_ids) != len(words):
            return 0, []
        if not word_ids and not authors and not multi_word:
            return 0, []

        # Each document occurs only once in a word's posting list.
        scores = np.zeros(len(self.boost))
        matched = np.zeros(len(self.boost), dtype=np.int32)
        tiers = np.zeros(len(self.boost), dtype=np.int8)
        for doc_id, tier in authors.items():
            tiers[doc_id] = tier

        possible_phrase = None
        check_phrase = multi_word
        for word_id in word_ids:
            ids, title, abstract, author = self.postings(word_id, cache)
            if not len(ids):
                continue
            idf = math.log(1 + self.num_docs / len(ids))
            # Keep author scoring separate so author-only queries ignore content.
            score = AUTHOR_WEIGHT * bm25_tf(author / self.author_norm[ids])
            if not forced:
                # BM25F saturates the combined normalized content frequency once.
                content_tf = (TITLE_WEIGHT * title / self.title_norm[ids]
                              + ABSTRACT_WEIGHT * abstract / self.abstract_norm[ids])
                score += bm25_tf(content_tf)
                matched[ids] += (title > 0) | (abstract > 0)
                if check_phrase:
                    titles = set(ids[title > 0].tolist())
                    possible_phrase = titles if possible_phrase is None else possible_phrase & titles
                    check_phrase = bool(possible_phrase)
            scores[ids] += idf * score

        # Barrels narrow the candidates. Check literal words to distinguish
        # stem collisions and require stopwords omitted from the index.
        if multi_word:
            # A query made entirely of stopwords has no indexed stems.
            candidates = np.flatnonzero(matched == len(word_ids)) if word_ids else self.content
            required = [f" {word} " for word in dict.fromkeys(raw_words)]
            content = np.zeros(len(self.boost), dtype=bool)
            for doc_id in candidates:
                paper_text = self.content[doc_id]
                content[doc_id] = all(word in paper_text for word in required)
        else:
            content = matched > 0

        # Only titles containing every stem can get the phrase bonus.
        for doc_id in possible_phrase or ():
            title = self.metadata[doc_id].get("title", "")
            if content[doc_id] and contains_phrase(tokenize(title), raw_words):
                scores[doc_id] *= PHRASE_BOOST

        # Sort by matches, author tier and boosted score, then by smaller document ID.
        pool = np.flatnonzero(content | (tiers > 0))
        if offset >= len(pool):
            return len(pool), []
        scores *= self.boost
        order = np.lexsort((pool, -scores[pool], -tiers[pool], -matched[pool]))
        best = pool[order[offset:offset + limit]]
        return len(pool), [(int(doc), float(scores[doc])) for doc in best]

    def search(self, query, page=1, page_size=10):
        start = time.perf_counter()
        page = max(1, page)
        page_size = max(1, page_size)
        offset = (page - 1) * page_size
        total, ranked = self.rank(query, offset, page_size, page_size)

        # ---------- Prepare result records ----------
        results = []
        for i, (doc_id, final_score) in enumerate(ranked):
            metadata = self.metadata[doc_id]

            # Keep only the first 3 authors for the search preview.
            # The complete author list remains in the original metadata.
            author_preview, author_count = format_authors(
                metadata.get("authors", "")
            )

            results.append({
                "rank": (page - 1) * page_size + i + 1,
                "doc_id": doc_id,
                "score": round(final_score, 3),
                "id": metadata.get("id"),
                "authors": author_preview,
                "author_count": author_count,
                "has_more_authors": author_count > 3,
                "title": metadata.get("title") or "Untitled",
                "abstract": metadata.get("snippet", ""),
                "categories": metadata.get("categories", []),
                "year": metadata.get("year"),
                "update_date": metadata.get("update_date"),
                "n_versions": metadata.get("n_versions"),
            })

        return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "time_ms": (
                time.perf_counter() - start
            ) * 1000,
            "results": results
        }

    # ---------- Full document retrieval ----------

    def get_document(self, doc_id):
        """Retrieve a complete document using its byte offset."""

        doc_id = int(doc_id)

        # Uploaded papers are stored separately from the original dataset.
        if doc_id in self.added_documents:
            return {**self.added_documents[doc_id], "doc_id": doc_id}

        entry = self.doc_offsets.get(doc_id)
        if entry is None or doc_id not in self.metadata:
            return None

        doc = read_paper(entry, self.metadata[doc_id]["id"])
        doc["doc_id"] = doc_id

        return doc


# ---------- Command-line testing ----------

if __name__ == "__main__":

    engine = SearchEngine()

    if len(sys.argv) > 2 and sys.argv[1] == "--doc":

        result = engine.get_document(sys.argv[2])
        print(json.dumps(result, indent=2, ensure_ascii=False))

    else:

        query = " ".join(sys.argv[1:]) or "machine learning"
        result = engine.search(query)

        print("\n" + "=" * 60)
        print("                 SEARCH RESULTS")
        print("=" * 60)

        print(f'Query:        "{query}"')
        print(f'Total results: {result["total"]}')
        print(f'Search time:   {result["time_ms"]:.2f} ms')
        print(f'Page:          {result["page"]}')
        print()

        for item in result["results"]:

            print("-" * 60)
            print(f'#{item["rank"]}  |  Score: {item["score"]:.3f}')
            print("-" * 60)

            print(f'Title:    {item["title"]}')
            print(f'Authors:  {item["authors"]}')
            print(f'Year:     {item["year"]}')
            print(f'Updated:  {item["update_date"]}')
            print(f'Versions: {item["n_versions"]}')
            print(f'Categories: {", ".join(item["categories"])}')
            print(f'ArXiv ID: {item["id"]}')

            print("\nAbstract:")
            print(f'{item["abstract"]}\n')

        print("=" * 60)
        print(
            f'Showing {len(result["results"])} '
            f'of {result["total"]} results'
        )
        print("=" * 60)
