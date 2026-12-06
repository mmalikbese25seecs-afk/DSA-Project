# importing files and libraries
import heapq # selects highest ranked documents
import json
import math
import re
import sys
import time
from collections import defaultdict # automatically initializes missing keys
from pathlib import Path

# importing preprocess to tokenize and normalize query and metadata text
from preprocess import preprocess
# importing BarrelReader to read postings from barrels
from barrels import BarrelReader


# ---------- File paths -----------
BASE = Path(__file__).parent.parent
INDEX_DIR = BASE / "index"

LEXICON = INDEX_DIR / "lexicon.json"
METADATA = INDEX_DIR / "doc_metadata.json"
DOCS = INDEX_DIR / "documents.jsonl"
DOC_OFFSETS = INDEX_DIR / "doc_offsets.json"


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

# function to calculate BM25-style term frequency
# to make sure that the term frequency does not grow linearly with the number of occurrences
def bm25_tf(freq, k1=BM25_K1):
    """
    Calculate the BM25-style term-frequency saturation component.

    This is not complete BM25 because it does not use document-length
    normalization.
    """
    if freq <= 0:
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

        self.doc_offsets = {
            int(k): v for k, v in load_json(DOC_OFFSETS).items()
        }

        # reader loads posting lists directly from binary barrels
        self.reader = BarrelReader()

        self.num_docs = len(self.metadata)

        # calculate metadata boosts once instead of during every query
        self.boost = self._build_boosts()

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

        boost = {}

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
            cache[word_id] = self.reader.get_postings(word_id)

        return cache[word_id]

    # ---------- Author search ----------
    # determines how well the author names match the query tokens and returns a tiered score
    def author_tier(self, doc_id, query_set):
        """
        Return the author-match level:
        2 = exact author-name match
        1 = partial author-name match
        0 = no author-name match
        """
        # Get author names for the document.
        authors = self.metadata.get(doc_id, {}).get("authors", "")
        # splits the author names and checks if the query tokens match any of them
        for name in split_authors(authors):
        
            tokens = set(preprocess(name, is_name=True))

            if tokens == query_set:
                return 2

            if query_set <= tokens:
                return 1

        return 0
    # finds all documents whose author names match all query tokens
    def author_docs(self, text, cache):
        """Find documents whose author names match all query tokens."""

        query_set = set(preprocess(text, is_name=True))

        if not query_set:
            return {}

        # Get candidate documents from author posting lists
        # This also supports normal single-word searches
        candidates = None

        for token in query_set:

            word_id = self.lexicon.get(token)

            if word_id is None:
                return {}

            docs = {
                posting[0]
                for posting in self.postings(word_id, cache)
                if posting[3] > 0
            }

            # Intersect the lists so every query token is present
            candidates = (
                docs if candidates is None
                else candidates & docs
            )

            if not candidates:
                return {}

        # Confirm that all tokens belong to the same author name
        result = {}

        for doc_id in candidates:
            # makes sure that only those names are selected that contain all query tokens
            tier = self.author_tier(doc_id, query_set)

            if tier:
                result[doc_id] = tier

        return result

    # ---------- Query processing ----------
    # for title and abstract searches
    def query_word_ids(self, text):
        """Preprocess query and return unique known word IDs."""

        ids = []
        seen = set()

        for token in preprocess(text):

            word_id = self.lexicon.get(token)

            if word_id is not None and word_id not in seen:
                seen.add(word_id)
                ids.append(word_id)

        return ids


    # ---------- Main search ----------
    # searches for exactly one word in titles and abstracts
    def search(self, query, page=1, page_size=10):

        start = time.perf_counter()

        # validating pagination values
        page = max(1, page)
        page_size = max(1, page_size)

        # preprocessing the query
        query_tokens = preprocess(query.strip())

        # checking that the query contains exactly one searchable word
        if len(query_tokens) != 1:
            return {
                "total": 0,
                "page": page,
                "page_size": page_size,
                "time_ms": (time.perf_counter() - start) * 1000,
                "results": []
            }

        # getting the word ID from the lexicon
        token = query_tokens[0]
        word_id = self.lexicon.get(token)

        # returning no results if the word is not in the lexicon
        if word_id is None:
            return {
                "total": 0,
                "page": page,
                "page_size": page_size,
                "time_ms": (time.perf_counter() - start) * 1000,
                "results": []
            }

        # retrieving the posting list for the query word
        cache = {}
        postings = self.postings(word_id, cache)

        # keeping only documents where the word appears in the title or abstract
        content_postings = [
            posting for posting in postings
            if posting[1] > 0 or posting[2] > 0
        ]

        # calculating the number of documents containing the word
        df = len(content_postings)

        # returning no results if the word has no title or abstract matches
        if df == 0:
            return {
                "total": 0,
                "page": page,
                "page_size": page_size,
                "time_ms": (time.perf_counter() - start) * 1000,
                "results": []
            }

        # calculating inverse document frequency
        idf = math.log(1 + self.num_docs / df)

        # calculating relevance scores for each document
        scores = {}

        for doc_id, tf, af, uf in content_postings:

            score = (
                TITLE_WEIGHT * bm25_tf(tf)
                + ABSTRACT_WEIGHT * bm25_tf(af)
            )

            # applying the recency and version boosts
            scores[doc_id] = (
                idf
                * score
                * self.boost.get(doc_id, 1.0)
            )

        # selecting the highest-ranked documents
        top = heapq.nlargest(
            page * page_size,
            scores,
            key=lambda doc_id: (scores[doc_id], -doc_id)
        )

        # selecting results for the requested page
        page_results = top[
            (page - 1) * page_size: page * page_size
        ]

        # preparing the result records
        results = []

        for i, doc_id in enumerate(page_results):

            metadata = self.metadata.get(doc_id, {})

            # getting a preview of the first three authors
            author_preview, author_count = format_authors(
                metadata.get("authors", "")
            )

            results.append({
                "rank": (page - 1) * page_size + i + 1,
                "doc_id": doc_id,
                "score": round(scores[doc_id], 3),
                "id": metadata.get("id"),
                "authors": author_preview,
                "author_count": author_count,
                "has_more_authors": author_count > 3,
                "title": metadata.get("title") or "Untitled",
                "abstract": metadata.get("snippet", ""),
                "categories": metadata.get("categories", []),
                "year": metadata.get("year"),
            })

        # returning the search results and execution details
        return {
            "total": len(scores),
            "page": page,
            "page_size": page_size,
            "time_ms": (time.perf_counter() - start) * 1000,
            "results": results
        }

    # ---------- Full document retrieval ----------

    def get_document(self, doc_id):
        """Retrieve a complete document using its byte offset."""

        doc_id = int(doc_id)

        entry = self.doc_offsets.get(doc_id)

        if entry is None:
            return None

        offset, length = entry

        with open(DOCS, "rb") as f:
            f.seek(offset)
            doc = json.loads(f.read(length))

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
            print(f'ArXiv ID: {item["id"]}')

            print("\nAbstract:")
            print(f'{item["abstract"]}\n')

        print("=" * 60)
        print(
            f'Showing {len(result["results"])} '
            f'of {result["total"]} results'
        )
        print("=" * 60)
