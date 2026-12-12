import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from preprocess import STOPWORDS, preprocess_doc

BASE = Path(__file__).parent.parent

DATASET = BASE / "data" / "arxiv_cs_100k.jsonl"
GLOVE = BASE / "data" / "glove.6B.100d.txt"
VECTORS_FILE = BASE / "index" / "doc_vectors.npy"
IDS_FILE = BASE / "index" / "doc_vector_ids.npy"
IDF_FILE = BASE / "index" / "semantic_idf.json"
# created by build_metadata.py
METADATA = BASE / "index" / "doc_metadata.json"
DOCS = BASE / "index" / "documents.jsonl"
DOC_OFFSETS = BASE / "index" / "doc_offsets.json"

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

    rows = [words[token] for token in known]

    # Rare words get more weight; unseen words count as the rarest
    default = max(idf.values())
    weights = [idf.get(token, default) for token in known]

    # Weighted average of word vectors
    vector = np.average(matrix[rows], axis=0, weights=weights)

    # Calculate magnitude
    magnitude = np.linalg.norm(vector)

    if magnitude == 0:
        return None

    # Normalize vector
    return vector / magnitude


# ---------- READ PAPERS ----------

def read_papers():
    """Yield (doc_id, text) using the same skip rule as the indexes."""

    with open(DATASET, encoding="utf-8") as file:

        for doc_id, line in enumerate(file, start=1):

            record = json.loads(line)

            if preprocess_doc(record) is None:
                continue

            title = record.get("title") or ""
            abstract = record.get("abstract") or ""

            yield doc_id, title + " " + abstract


def compute_idf():

    counts = Counter()
    total = 0

    for _, text in read_papers():
        counts.update(set(tokenize(text)))
        total += 1

    if not counts:
        raise ValueError("No words found in the dataset.")

    return {
        word: math.log((total + 1) / (count + 1)) + 1
        for word, count in counts.items()
    }


# ---------- BUILD DOCUMENT EMBEDDINGS ----------

def build():

    start = time.perf_counter()

    words, matrix = load_glove(GLOVE)

    doc_ids = []
    doc_vectors = []

    skipped = 0

    print("Counting word frequencies ...")
    idf = compute_idf()

    for doc_id, text in read_papers():

        vector = embed(text, words, matrix, idf)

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

    with open(IDF_FILE, "w", encoding="utf-8") as file:
        json.dump(idf, file)

    elapsed = time.perf_counter() - start

    print("\nEmbedding generation complete!")
    print("Documents embedded:", len(doc_ids))
    print("Documents without GloVe words:", skipped)
    print("Embedding dimensions:", matrix.shape[1])
    print(f"Time taken: {elapsed:.2f} seconds")


# ---------- LOAD DOCUMENT INFORMATION ----------

def load_json(path):

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def show_paper(doc_id, offsets):
    """Jump straight to one full record in documents.jsonl."""

    position, length = offsets[str(doc_id)]

    with open(DOCS, "rb") as file:
        file.seek(position)
        paper = json.loads(file.read(length))

    print("\nTitle:", paper["title"])
    print("Authors:", paper["authors"])
    print("Year:", paper["year"])
    print("Categories:", " ".join(paper["categories"]))
    print("\nAbstract:", paper["abstract"])


# ---------- SEMANTIC SEARCH ----------

def search(query, words, matrix, idf, doc_vectors, doc_ids):

    query_vector = embed(query, words, matrix, idf)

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

def run_query(query, words, matrix, idf, doc_vectors, doc_ids, documents):

    start = time.perf_counter()

    ids, scores = search(
        query,
        words,
        matrix,
        idf,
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

        doc = documents[str(doc_id)]

        print(f"\nRank: {rank}")
        print("Document ID:", int(doc_id))
        print("Similarity Score:", round(float(score), 4))
        print("Title:", doc["title"])
        print("Authors:", doc["authors"])
        print("Abstract:", doc["snippet"])

        print("-" * 70)

    print(f"\nSearch Time: {elapsed:.2f} ms")
    print("=" * 70)

    return ids


# ---------- MAIN FUNCTION ----------

def main():

    if len(sys.argv) > 1 and sys.argv[1].lower() == "build":

        build()
        return

    # Check required files
    for path in (VECTORS_FILE, IDS_FILE, IDF_FILE, GLOVE,
                 METADATA, DOCS, DOC_OFFSETS):

        if not path.exists():

            raise FileNotFoundError(
                f"Missing file: {path}\n"
                "First run:\n"
                "python src/build_metadata.py\n"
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

    # Load search-result information
    documents = load_json(METADATA)
    offsets = load_json(DOC_OFFSETS)
    idf = load_json(IDF_FILE)
    results = []

    print("\nSemantic Search Engine Ready!")
    print("Documents available:", len(doc_ids))
    print("Type a result's rank to open it, or 'quit' to exit.")

    while True:

        query = input("\nEnter search query: ").strip()

        if query.lower() in ("quit", "exit", "q"):
            break

        if not query:
            continue

        # a number opens that result from the last search
        if query.isdecimal() and 1 <= int(query) <= len(results):
            show_paper(int(results[int(query) - 1]), offsets)
            continue

        results = run_query(
            query,
            words,
            matrix,
            idf,
            doc_vectors,
            doc_ids,
            documents
        )


if __name__ == "__main__":
    main()