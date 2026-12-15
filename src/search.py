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
