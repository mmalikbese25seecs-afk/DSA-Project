import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from build_metadata import DATA as DATASET, DOC_OFFSETS, read_paper
from preprocess import STOPWORDS, preprocess_doc

BASE = Path(__file__).parent.parent


GLOVE = BASE / "data" / "glove.6B.100d.txt"
VECTORS_FILE = BASE / "index" / "doc_vectors.npy"
IDS_FILE = BASE / "index" / "doc_vector_ids.npy"
IDF_FILE = BASE / "index" / "semantic_idf.json"
# created by build_metadata.py
METADATA = BASE / "index" / "doc_metadata.json"

TOP_K = 10

_TOKEN = re.compile(r"[a-z0-9]+")
_LATEX_MATH = re.compile(r"\$[^$]*\$")


# ---------- TEXT TOKENIZATION ----------

def tokenize(text):

    text = _LATEX_MATH.sub(" ", text or "").lower()

    tokens = [
        word for word in _TOKEN.findall(text)
        if len(word) >= 2 and word not in STOPWORDS
    ]

    return tokens


# ---------- LOAD GLOVE VECTORS ----------

def load_glove(path):

    print(f"Loading GloVe vectors from {path} ...")

    words = {}
    vectors = []

    with open(path, encoding="utf-8") as file:

        for line in file:

            parts = line.rstrip().split()

            if len(parts) < 2:
                continue

            word = parts[0]

            try:
                vector = np.asarray(parts[1:], dtype=np.float32)
            except ValueError:
                continue

            if word in words:
                continue

            words[word] = len(vectors)
            vectors.append(vector)

    if not vectors:
        raise ValueError("No valid GloVe vectors found.")

    matrix = np.vstack(vectors)

    print(f"Loaded {len(words)} words.")
    print(f"Vector dimensions: {matrix.shape[1]}")

    return words, matrix


# ---------- TEXT TO VECTOR ----------

def embed(text, words, matrix, idf):

    tokens = tokenize(text)

    known = [token for token in tokens if token in words]

    if not known:
        return None
