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
# Field-length normalization parameters for BM25F
TITLE_B = 0.75
ABSTRACT_B = 0.75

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
    """

    if freq <= 0:
        return 0.0

    return (freq * (k1 + 1)) / (freq + k1)
# Calculate BM25F score using title and abstract field lengths.
def bm25f_tf(title_tf, abstract_tf, title_len, abstract_len,
             avg_title_len, avg_abstract_len, k1=BM25_K1):

    # Avoid division by zero if average field lengths are unavailable.
    title_norm = (
        1 - TITLE_B + TITLE_B * title_len / avg_title_len
        if avg_title_len > 0 else 1
    )

    abstract_norm = (
        1 - ABSTRACT_B + ABSTRACT_B * abstract_len / avg_abstract_len
        if avg_abstract_len > 0 else 1
    )

    # Normalize term frequency separately for each field.
    normalized_tf = (
        TITLE_WEIGHT * title_tf / title_norm
        + ABSTRACT_WEIGHT * abstract_tf / abstract_norm
    )

    # Apply BM25 term-frequency saturation to the combined value.
    if normalized_tf <= 0:
        return 0.0

    return (
        normalized_tf * (k1 + 1)
    ) / (normalized_tf + k1)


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

        # Calculate average title and abstract lengths for BM25F.
        self.avg_title_len = (
            sum(m.get("title_len", 0) for m in self.metadata.values())
            / self.num_docs if self.num_docs else 0
        )

        self.avg_abstract_len = (
            sum(m.get("abstract_len", 0) for m in self.metadata.values())
            / self.num_docs if self.num_docs else 0
        )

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

            docs = {
                posting[0]
                for posting in self.postings(word_id, cache)
                if posting[3] > 0
            }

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

    # ---------- Query processing ----------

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

    def search(self, query, page=1, page_size=10):

        start = time.perf_counter()

        # Validate pagination values.
        page = max(1, page)
        page_size = max(1, page_size)

        text = query.strip()

        # author: means search only in author names.
        forced = text.lower().startswith("author:")

        if forced:
            text = text[7:].strip()

        # Cache posting lists so the same word is not read repeatedly.
        cache = {}

        authors = self.author_docs(text, cache)

        # Forced author searches do not search title or abstract.
        query_tokens = preprocess(text) if not forced else []

        word_ids = (
            self.query_word_ids(text)
            if not forced else []
        )

        scores = defaultdict(float)

        # Counts title and abstract matches, not author matches.
        matched = defaultdict(int)

        # ---------- Calculate content scores ----------

        for word_id in word_ids:

            postings = self.postings(word_id, cache)

            if not postings:
                continue

            # Number of documents containing this word.
            df = len(postings)

            # Inverse document frequency.
            idf = math.log(1 + self.num_docs / df)

            for doc_id, tf, af, uf in postings:

                # Get document field lengths from metadata.
                metadata = self.metadata.get(doc_id, {})

                title_len = metadata.get("title_len", 0)
                abstract_len = metadata.get("abstract_len", 0)

                # Calculate combined BM25F title and abstract score.
                score = bm25f_tf(
                    tf,
                    af,
                    title_len,
                    abstract_len,
                    self.avg_title_len,
                    self.avg_abstract_len
                )

                # Keep author scoring separate from BM25F.
                if uf:
                    score += AUTHOR_WEIGHT * bm25_tf(uf)

                scores[doc_id] += idf * score

                # Only title and abstract matches count toward
                # the AND-search matching requirement.
                if tf > 0 or af > 0:
                    matched[doc_id] += 1

        # ---------- Score forced author-only searches ----------

        if forced:

            author_tokens = set(preprocess(text, is_name=True))

            for token in author_tokens:

                word_id = self.lexicon.get(token)

                if word_id is None:
                    continue

                postings = self.postings(word_id, cache)

                if not postings:
                    continue

                df = len(postings)
                idf = math.log(1 + self.num_docs / df)

                for doc_id, tf, af, uf in postings:

                    if uf > 0:
                        scores[doc_id] += (
                            idf * AUTHOR_WEIGHT * bm25_tf(uf)
                        )

        # ---------- AND search with partial fallback ----------

        n = len(word_ids)

        content_docs = {
            doc_id for doc_id in scores
            if matched[doc_id] > 0
        }

        exact_docs = {
            doc_id for doc_id in content_docs
            if matched[doc_id] == n
        }

        if n == 0:
            content = set()

        elif len(exact_docs) >= page_size:
            # Enough exact matches: return exact matches only.
            content = exact_docs

        else:
            # Otherwise, include partial content matches too.
            content = content_docs

        # ---------- Exact title phrase bonus ----------

        if len(query_tokens) > 1:

            for doc_id in content:

                title = self.metadata.get(doc_id, {}).get(
                    "title", ""
                )

                title_tokens = preprocess(title)

                if contains_phrase(title_tokens, query_tokens):
                    scores[doc_id] *= PHRASE_BOOST

        # ---------- Combine content and author results ----------

        pool = content | set(authors)

        # ---------- Apply ranking ----------

        def rank_key(doc_id):

            final_score = (
                scores[doc_id]
                * self.boost.get(doc_id, 1.0)
            )

            return (
                matched.get(doc_id, 0),
                authors.get(doc_id, 0),
                final_score,
                -doc_id
            )

        # Get the highest-ranked documents.
        k = page * page_size

        top = heapq.nlargest(
            k,
            pool,
            key=rank_key
        )

        page_results = top[
            (page - 1) * page_size:k
        ]

        # ---------- Prepare result records ----------

        results = []

        for i, doc_id in enumerate(page_results):

            metadata = self.metadata.get(doc_id, {})

            # Calculate the final score after metadata boosts.
            final_score = (
                scores[doc_id]
                * self.boost.get(doc_id, 1.0)
            )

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
            })

        return {
            "total": len(pool),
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
