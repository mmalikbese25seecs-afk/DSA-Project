
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

from preprocess import STOPWORDS

BASE = Path(__file__).parent.parent

DATASET = BASE / "data" / "arxiv_cs_100k.jsonl"
GLOVE = BASE / "data" / "glove.6B.100d.txt"
VECTORS_FILE = BASE / "index" / "doc_vectors.npy"
IDS_FILE = BASE / "index" / "doc_vector_ids.npy"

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

def embed(text, words, matrix):

    tokens = tokenize(text)

    rows = [
        words[token]
        for token in tokens
        if token in words
    ]

    if not rows:
        return None

    # Average word vectors
    vector = matrix[rows].mean(axis=0)

    # Calculate magnitude
    magnitude = np.linalg.norm(vector)

    if magnitude == 0:
        return None

    # Normalize vector
    return vector / magnitude


# ---------- BUILD DOCUMENT EMBEDDINGS ----------

def build():

    start = time.perf_counter()

    words, matrix = load_glove(GLOVE)

    doc_ids = []
    doc_vectors = []

    skipped = 0

    with open(DATASET, encoding="utf-8") as file:

        for doc_id, line in enumerate(file, start=1):

            record = json.loads(line)

            title = record.get("title") or ""
            abstract = record.get("abstract") or ""

            text = title + " " + abstract

            vector = embed(text, words, matrix)

            if vector is None:
                skipped += 1
                continue

            doc_ids.append(doc_id)
            doc_vectors.append(vector)

            if len(doc_ids) % 10000 == 0:
                print(f"{len(doc_ids)} documents embedded")

    if not doc_vectors:
        raise ValueError("No document embeddings were generated.")

    VECTORS_FILE.parent.mkdir(parents=True, exist_ok=True)

    np.save(
        VECTORS_FILE,
        np.vstack(doc_vectors).astype(np.float32)
    )

    np.save(
        IDS_FILE,
        np.asarray(doc_ids, dtype=np.int64)
    )

    elapsed = time.perf_counter() - start

    print("\nEmbedding generation complete!")
    print("Documents embedded:", len(doc_ids))
    print("Documents skipped:", skipped)
    print("Embedding dimensions:", matrix.shape[1])
    print(f"Time taken: {elapsed:.2f} seconds")


# ---------- LOAD DOCUMENT INFORMATION ----------

def load_documents():

    documents = {}

    with open(DATASET, encoding="utf-8") as file:

        for doc_id, line in enumerate(file, start=1):

            record = json.loads(line)

            documents[doc_id] = {
                "title": record.get("title") or "",
                "abstract": record.get("abstract") or ""
            }

    return documents


# ---------- SEMANTIC SEARCH ----------

def search(query, words, matrix, doc_vectors, doc_ids):

    query_vector = embed(query, words, matrix)

    if query_vector is None:

        print("No usable query words found in GloVe.")
        return (
            np.array([], dtype=np.int64),
            np.array([], dtype=np.float32)
        )

    # Calculate cosine similarity
    # Both document and query vectors are normalized
    scores = doc_vectors @ query_vector

    # Find top K documents
    top_indices = np.argsort(-scores)[:TOP_K]

    matching_ids = doc_ids[top_indices]
    matching_scores = scores[top_indices]

    return matching_ids, matching_scores


# ---------- DISPLAY SEARCH RESULTS ----------

def run_query(query, words, matrix, doc_vectors, doc_ids, documents):

    start = time.perf_counter()

    ids, scores = search(
        query,
        words,
        matrix,
        doc_vectors,
        doc_ids
    )

    elapsed = (time.perf_counter() - start) * 1000

    print("\n" + "=" * 70)
    print("SEMANTIC SEARCH RESULTS")
    print("=" * 70)

    print("Query:", query)
    print("Results found:", len(ids))

    if len(ids) == 0:
        print("\nNo matching documents found.")

    for rank, (doc_id, score) in enumerate(
        zip(ids, scores), start=1
    ):

        doc = documents[int(doc_id)]

        print(f"\nRank: {rank}")
        print("Document ID:", int(doc_id))
        print("Similarity Score:", round(float(score), 4))
        print("Title:", doc["title"])
        print("Abstract:", doc["abstract"])

        print("-" * 70)

    print(f"\nSearch Time: {elapsed:.2f} ms")
    print("=" * 70)


# ---------- MAIN FUNCTION ----------

def main():

    if len(sys.argv) > 1 and sys.argv[1].lower() == "build":

        build()
        return

    # Check required files
    for path in (VECTORS_FILE, IDS_FILE, GLOVE):

        if not path.exists():

            raise FileNotFoundError(
                f"Missing file: {path}\n"
                "Generate embeddings using:\n"
                "python src/semantic_search.py build"
            )

    # Load model and saved embeddings
    words, matrix = load_glove(GLOVE)

    doc_vectors = np.load(VECTORS_FILE)
    doc_ids = np.load(IDS_FILE)

    if len(doc_vectors) != len(doc_ids):
        raise ValueError("Document vectors and IDs do not match.")

    if doc_vectors.shape[1] != matrix.shape[1]:
        raise ValueError("Embedding dimensions do not match GloVe.")

    # Load document titles and abstracts
    documents = load_documents()

    print("\nSemantic Search Engine Ready!")
    print("Documents available:", len(doc_ids))
    print("Enter 'quit' to exit.")

    while True:

        query = input("\nEnter search query: ").strip()

        if query.lower() in ("quit", "exit", "q"):
            break

        if not query:
            continue

        run_query(
            query,
            words,
            matrix,
            doc_vectors,
            doc_ids,
            documents
        )


if __name__ == "__main__":
    main()
