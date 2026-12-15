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
from build_metadata import DOC_OFFSETS, read_paper
from preprocess import preprocess
# importing BarrelReader to read postings from barrels
from barrels import BarrelReader


# ---------- File paths -----------
BASE = Path(__file__).parent.parent
INDEX_DIR = BASE / "index"

LEXICON = INDEX_DIR / "lexicon.json"
METADATA = INDEX_DIR / "doc_metadata.json"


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


class SearchEngine:
    """Search the on-disk postings and any papers added since indexing."""

    def __init__(self):
        self.lexicon = load_json(LEXICON)
        self.metadata = {int(key): value for key, value in load_json(METADATA).items()}
        self.reader = BarrelReader()
        self.semantic = None
        self.added_documents = {}
        self.refresh_ranking_stats()

    def refresh_ranking_stats(self):
        count = len(self.metadata) or 1
        self.avg_title = sum(p["title_len"] for p in self.metadata.values()) / count or 1
        self.avg_abstract = sum(p["abstract_len"] for p in self.metadata.values()) / count or 1

    def search(self, query, page=1, page_size=10):
        start = time.perf_counter()
        field, separator, value = query.partition(":")
        author_only = separator and field.strip().lower() == "author"
        tokens = [] if author_only else preprocess(query)
        # Names retain their original spelling in the index, including suffixes.
        names = set(preprocess(value if author_only else query, is_name=True))
        stems = set(tokens)
        scores = defaultdict(float)
        # Only titles containing every query stem can earn a phrase boost.
        possible_phrase = None
        for word in sorted(stems | names):
            word_id = self.lexicon.get(word)
            if word_id is None:
                if word in stems:
                    possible_phrase = set()
                continue
            postings = self.reader.get_postings(word_id)
            if len(tokens) > 1 and word in stems:
                titles = {doc for doc, title, _, _ in postings if title}
                possible_phrase = titles if possible_phrase is None else possible_phrase & titles
            idf = math.log((len(self.metadata) + 1) / (len(postings) + 0.5))
            for doc_id, title, abstract, author in postings:
                freq = AUTHOR_WEIGHT * author if word in names else 0
                if word in stems:
                    paper = self.metadata[doc_id]
                    freq += TITLE_WEIGHT * title / (0.25 + 0.75 * paper["title_len"] / self.avg_title)
                    freq += ABSTRACT_WEIGHT * abstract / (0.25 + 0.75 * paper["abstract_len"] / self.avg_abstract)
                if freq:
                    scores[doc_id] += idf * bm25_tf(freq)

        if author_only and len(names) > 1:
            # A full name should match one author, not parts of two coauthors.
            scores = {
                doc: score for doc, score in scores.items()
                if any(names.issubset(preprocess(name, is_name=True))
                       for name in split_authors(self.metadata[doc]["authors"]))
            }

        year = time.localtime().tm_year
        for doc_id, score in scores.items():
            paper = self.metadata[doc_id]
            if possible_phrase and doc_id in possible_phrase and contains_phrase(preprocess(paper["title"]), tokens):
                score *= PHRASE_BOOST
            published = str(paper.get("year") or "")
            versions = str(paper.get("n_versions") or "")
            if published.isdecimal() and len(published) == 4:
                score += RECENCY_WEIGHT / (1 + max(0, year - int(published)))
            if versions.isdecimal() and len(versions) <= 9:
                score += VERSION_WEIGHT * math.log(max(1, int(versions)))
            scores[doc_id] = score

        end = page * page_size
        ranked = heapq.nlargest(end, scores, key=scores.get)
        return {
            "results": [{"doc_id": doc, "score": scores[doc]} for doc in ranked[end - page_size:]],
            "total": len(scores),
            "page_size": page_size,
            "time_ms": (time.perf_counter() - start) * 1000,
        }
