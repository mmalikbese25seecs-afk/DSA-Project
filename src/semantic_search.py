import json
import math
import re
import time
from collections import Counter
from copy import copy
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from build_metadata import DATA as DATASET, METADATA
from preprocess import STOPWORDS

BASE = Path(__file__).parent.parent


GLOVE = BASE / "data" / "glove.6B.100d.txt"
INDEX = BASE / "index" / "semantic.npz"
DIMENSIONS = 100
TITLE_WEIGHT = 4
MAX_RESULTS = 100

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

            if len(parts) != DIMENSIONS + 1:
                continue

            word = parts[0]
            if not _TOKEN.fullmatch(word) or len(word) < 2 or word in STOPWORDS:
                continue

            try:
                vector = np.asarray(parts[1:], dtype=np.float32)
            except ValueError:
                continue

            if word in words or not np.isfinite(vector).all():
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

def embed(tokens, words, matrix, idf):
    """Compute an IDF-weighted mean of unstemmed GloVe word vectors."""
    indices = [words[t] for t in tokens if t in words]
    if not indices:
        return None
    weights = idf[indices]
    return np.einsum("i,ij->j", weights, matrix[indices]) / weights.sum()


def paper_tokens(record):
    return tokenize(record.get("title")) * TITLE_WEIGHT + tokenize(record.get("abstract"))


def records(metadata):
    """Use the same line numbers and skipped documents as the keyword index."""
    with DATASET.open(encoding="utf-8") as source:
        for doc_id, line in enumerate(source, 1):
            if doc_id in metadata:
                record = json.loads(line)
                if record["id"] != metadata[doc_id]["id"]:
                    raise ValueError("Dataset and metadata disagree. Rebuild the keyword indexes.")
                yield doc_id, paper_tokens(record)


def signature():
    # Rebuild after changes to any data source or the embedding recipe.
    return json.dumps([1, TITLE_WEIGHT, DIMENSIONS, sorted(STOPWORDS)] + [
        (path.stat().st_size, path.stat().st_mtime_ns)
        for path in (DATASET, GLOVE, METADATA)
    ])


def build_index(metadata):
    start = time.perf_counter()
    stamp = signature()
    words, matrix = load_glove(GLOVE)
    counts = Counter()
    for _, tokens in records(metadata):
        counts.update(set(tokens))
    # A rare term should carry more weight than frequent academic vocabulary.
    idf = np.array([1 + math.log((len(metadata) + 1) / (counts[w] + 1))
                    for w in words], dtype=np.float32)
    del counts
    vectors = np.zeros((len(metadata), DIMENSIONS), dtype=np.float32)
    ids = []
    for doc_id, tokens in records(metadata):
        vector = embed(tokens, words, matrix, idf)
        if vector is not None:
            vectors[len(ids)] = vector
            ids.append(doc_id)
    if not ids:
        raise ValueError("No documents have GloVe vocabulary coverage.")
    vectors = vectors[:len(ids)]
    # Remove the shared background of the corpus, then normalize each row.
    center = vectors.mean(axis=0)
    vectors -= center
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors /= np.where(norms > 0, norms, 1)
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=INDEX.parent, delete=False) as temp:
        path = Path(temp.name)
    try:
        with path.open("wb") as out:
            np.savez(out, stamp=stamp, vocabulary="\n".join(words), matrix=matrix,
                     idf=idf, center=center, ids=ids, vectors=vectors)
        path.replace(INDEX)
    finally:
        path.unlink(missing_ok=True)
    print(f"Embedded {len(ids)}/{len(metadata)} papers in {time.perf_counter()-start:.1f}s")


class SemanticIndex:
    def __init__(self, metadata, *, prebuilt=False):
        # A release validates its cache when packaged. The runtime needs no raw GloVe.
        if not prebuilt:
            self._ensure_current(metadata)
        self._load()

    @staticmethod
    def _ensure_current(metadata):
        current = False
        if INDEX.exists():
            with np.load(INDEX, allow_pickle=False) as cache:
                current = cache["stamp"].item() == signature()
        if not current:
            build_index(metadata)

    def _load(self):
        with np.load(INDEX, allow_pickle=False) as cache:
            self.words = {word: i for i, word in enumerate(cache["vocabulary"].item().splitlines())}
            self.matrix = cache["matrix"]
            self.idf = cache["idf"]
            self.center = cache["center"]
            self.ids = cache["ids"]
            self.vectors = cache["vectors"]

    def unit_vector(self, tokens):
        vector = embed(tokens, self.words, self.matrix, self.idf)
        if vector is None:
            return None
        vector -= self.center
        length = np.linalg.norm(vector)
        return vector / length if length else None

    def with_documents(self, documents):
        """Keep the original search snapshot usable until the upload succeeds."""
        ids, vectors = [], []
        for doc_id, record in documents:
            vector = self.unit_vector(paper_tokens(record))
            if vector is not None:
                ids.append(doc_id)
                vectors.append(vector)
        if not ids:
            return self
        updated = copy(self)
        updated.ids = np.concatenate((self.ids, ids))
        updated.vectors = np.vstack((self.vectors, vectors))
        return updated

    def rank(self, query):
        """Select the top matches and preserve dataset order for equal scores."""
        vector = self.unit_vector(tokenize(query))
        if vector is None:
            return []

        # Unit vectors make the dot product equal to cosine similarity.
        scores = np.einsum("ij,j->i", self.vectors, vector)
        if len(scores) > MAX_RESULTS:
            cutoff = np.partition(scores, -MAX_RESULTS)[-MAX_RESULTS]
            best = np.flatnonzero(scores > max(0, cutoff))
            if cutoff > 0:
                ties = np.flatnonzero(scores == cutoff)[:MAX_RESULTS - len(best)]
                best = np.concatenate((best, ties))
        else:
            best = np.flatnonzero(scores > 0)
        ranked = best[np.argsort(-scores[best], kind="stable")]
        return list(zip(self.ids[ranked].tolist(), np.clip(scores[ranked], 0, 1).tolist()))

    def search(self, query, page=1, page_size=10):
        start = time.perf_counter()
        ranked = self.rank(query)
        offset = (page - 1) * page_size
        results = [{"doc_id": doc_id, "score": score}
                   for doc_id, score in ranked[offset:offset + page_size]]
        return {"results": results, "total": len(ranked), "page_size": page_size,
                "time_ms": (time.perf_counter() - start) * 1000}


if __name__ == "__main__":
    with METADATA.open(encoding="utf-8") as source:
        build_index({int(key): value for key, value in json.load(source).items()})
