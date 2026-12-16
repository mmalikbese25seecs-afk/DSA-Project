# Builds:
# 1. dataset_offsets.json - byte positions of papers in the original dataset
# 2. doc_metadata.json    - lightweight information for search results

import json
import time
from pathlib import Path

from preprocess import content_text, preprocess_doc

# Input files
BASE = Path(__file__).parent.parent
DATA = BASE / "data" / "arxiv_cs_100k.jsonl"
INDEX_DIR = BASE / "index"
FORWARD = INDEX_DIR / "forward_index.txt"

# Output files
DOC_OFFSETS = INDEX_DIR / "dataset_offsets.json"
METADATA = INDEX_DIR / "doc_metadata.json"

# Search results show only a snippet of the abstract.
SNIPPET_CHARS = 300


def clean(text):
    """Remove extra spaces and newlines."""
    return " ".join((text or "").split())


def make_snippet(text):
    """Create a short abstract preview."""
    if len(text) <= SNIPPET_CHARS:
        return text

    return text[:SNIPPET_CHARS].rsplit(" ", 1)[0] + "..."


def field_lengths(doc):
    """Count indexed tokens consistently for the dataset and uploaded papers."""
    return {
        "title_len": len(doc["title_tokens"]),
        "abstract_len": len(doc["abstract_tokens"]),
        "author_len": len(doc["author_tokens"]),
    }


def load_content(metadata):
    """Recover unstemmed words once at startup, including words beyond snippets."""
    content = {}
    with DATA.open("rb") as source:
        for doc_id, line in enumerate(source, 1):
            if doc_id in metadata:
                record = json.loads(line)
                if record["id"] != metadata[doc_id]["id"]:
                    raise ValueError("Dataset and metadata disagree. Rebuild the indexes.")
                content[doc_id] = content_text(record)
    if len(content) != len(metadata):
        raise ValueError("Dataset is missing indexed papers. Rebuild the indexes.")
    return content


def read_paper(entry, expected_id):
    """Read one record from the dataset for the paper details view."""
    position, length = entry
    with DATA.open("rb") as source:
        source.seek(position)
        record = json.loads(source.read(length))

    if record["id"] != expected_id:
        raise ValueError("Dataset and offsets disagree. Rebuild the indexes.")

    return {
        "id": record["id"],
        "title": clean(record.get("title")),
        "authors": clean(record.get("authors")),
        "abstract": clean(record.get("abstract")),
        "categories": (record.get("categories") or "").split(),
        "year": record.get("year"),
        "update_date": record.get("update_date"),
        "n_versions": record.get("n_versions", 1),
    }


def build_metadata():
    """Build the metadata files for the search engine."""
    start = time.time()

    if not DATA.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA}")

    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    metadata = {}
    offsets = {}
    skipped = 0

    # Count bytes in the original dataset, including line endings and
    # skipped records, so each offset points to the correct source line.
    position = 0
    with DATA.open("rb") as src:
        for doc_id, line in enumerate(src, start=1):
            start_byte = position
            position += len(line)
            record = json.loads(line)

            # Apply the same document skipping rule as the forward index.
            doc = preprocess_doc(record)
            if doc is None:
                skipped += 1
                continue

            # Remember where the source record starts and how many bytes it occupies.
            offsets[str(doc_id)] = [start_byte, len(line)]

            # Store the smaller record used to display search results.
            metadata[str(doc_id)] = {
                "id": record["id"],
                "title": clean(record.get("title")),
                "authors": clean(record.get("authors")),
                "snippet": make_snippet(clean(record.get("abstract"))),
                "categories": doc["categories"],
                "year": doc["year"],
                "update_date": doc["update_date"],
                "n_versions": doc["n_versions"],
                **field_lengths(doc),
            }

            if doc_id % 20000 == 0:
                print(f"{doc_id} lines read")

    # Save the lightweight search-result information.
    with METADATA.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False)

    # Save the document byte positions in the original dataset.
    with DOC_OFFSETS.open("w", encoding="utf-8") as f:
        json.dump(offsets, f, ensure_ascii=False)

    print(f"\nDocuments stored: {len(metadata)}")
    print(f"Documents skipped: {skipped}")
    print(f"Build time: {time.time() - start:.1f} seconds")

    # Compare the number of records with the forward index.
    if FORWARD.exists():
        with FORWARD.open(encoding="utf-8") as f:
            forward_docs = sum(1 for _ in f)

        status = "OK" if forward_docs == len(metadata) else "MISMATCH"

        print(
            f"Forward index: {forward_docs} docs | "
            f"Metadata: {len(metadata)} docs | {status}"
        )


if __name__ == "__main__":
    build_metadata()
