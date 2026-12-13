# Builds:
# 1. documents.jsonl   - complete paper records
# 2. doc_offsets.json  - byte positions of papers in documents.jsonl
# 3. doc_metadata.json - lightweight information for search results

import json
import time
from pathlib import Path
from preprocess import preprocess_doc, preprocess
# Input files
BASE = Path(__file__).parent.parent
DATA = BASE / "data" / "arxiv_cs_100k.jsonl"
if not DATA.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA}")

INDEX_DIR = BASE / "index"
FORWARD = INDEX_DIR / "forward_index.txt"
# Output files
DOCS = INDEX_DIR / "documents.jsonl"
DOC_OFFSETS = INDEX_DIR / "doc_offsets.json"
METADATA = INDEX_DIR / "doc_metadata.json"

# It will use only a snippet of abstract
SNIPPET_CHARS = 300
 
def clean(text):
    """Remove extra spaces and newlines."""
    return " ".join((text or "").split())

# making snippet
def make_snippet(text):
    """Create a short abstract preview."""
    if len(text) <= SNIPPET_CHARS:
        return text

    return text[:SNIPPET_CHARS].rsplit(" ", 1)[0] + "..."

# Builds metadata files for search engine
def build_metadata():
    start = time.time()

    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    metadata = {}
    offsets = {}
    skipped = 0

    # Write complete paper records to a separate file.
    with open(DATA, encoding="utf-8") as src, \
         open(DOCS, "wb") as store:

        for doc_id, line in enumerate(src, start=1):
            record = json.loads(line)

            # Apply exactly same document skipping rule as indexing.
            doc = preprocess_doc(record)

            if doc is None:
                skipped += 1
                continue

            # Complete record, used when opening a paper's details
            full = {
                "id": record["id"],
                "title": clean(record.get("title")),
                "authors": clean(record.get("authors")),
                "abstract": clean(record.get("abstract")),
                "categories": doc["categories"],
                "year": doc["year"],
                "update_date": doc["update_date"],
                "n_versions": doc["n_versions"],
            }

            # Converts record into UTF-8 JSON bytes
            data = (json.dumps(full, ensure_ascii=False) + "\n").encode("utf-8")

            # Remember where this record starts and how many bytes it occupies
            offsets[str(doc_id)] = [store.tell(), len(data)]

            # Writes complete record
            store.write(data)

            # Smaller record used to display search results
            metadata[str(doc_id)] = {
                "id": full["id"],
                "title": full["title"],
                "authors": full["authors"],
                "snippet": make_snippet(full["abstract"]),
                "categories": full["categories"],
                "year": full["year"],
                "update_date": full["update_date"],
                "n_versions": full["n_versions"],

                # Field lengths required for BM25F normalization
                "title_len": len(preprocess(full["title"])),
                "abstract_len": len(preprocess(full["abstract"])),
            }

            if doc_id % 20000 == 0:
                print(f"{doc_id} lines read")

    # Save the lightweight search-result information
    with open(METADATA, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False)

    # Save the document byte positions
    with open(DOC_OFFSETS, "w", encoding="utf-8") as f:
        json.dump(offsets, f, ensure_ascii=False)

    print(f"\nDocuments stored: {len(metadata)}")
    print(f"Documents skipped: {skipped}")
    print(f"Build time: {time.time() - start:.1f} seconds")

    # Compare number of records with forward index
    if FORWARD.exists():
        with open(FORWARD, encoding="utf-8") as f:
            forward_docs = sum(1 for _ in f)

        status = "OK" if forward_docs == len(metadata) else "MISMATCH"

        print(
            f"Forward index: {forward_docs} docs | "
            f"Metadata: {len(metadata)} docs | {status}"
        )


if __name__ == "__main__":
    build_metadata()
