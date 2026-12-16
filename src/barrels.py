# Barrels for inverted index storage
import json
import struct
import time
from contextlib import ExitStack # It will allow to open multiple files and ensure they are closed properly
from pathlib import Path

import numpy as np

BASE = Path(__file__).parent.parent

# Paths for the sources
SOURCE = BASE / "index" / "inverted_index.txt"
LEXICON = BASE / "index" / "lexicon.json"
# Paths for the barrels
BARREL_DIR = BASE / "index" / "barrels"
OFFSETS = BARREL_DIR / "offsets.json"

# fixed number of barrels to distribute postings across
NUM_BARRELS = 16

# Each posting has 4 fields: document ID, title frequency, abstract frequency, and author frequency
# Total 10 bytes per posting
POSTING = struct.Struct("<IHHH")
POSTING_TYPE = np.dtype([("doc", "<u4"), ("title", "<u2"), ("abstract", "<u2"), ("author", "<u2")])

# function to determine which barrel a word ID belongs to based on total vocabulary size
def barrel_of(word_id, vocab_size):
    if vocab_size <= 0:
        raise ValueError("Vocabulary size must be greater than zero")

    if not 0 <= word_id < vocab_size:
        raise ValueError(f"Invalid word ID: {word_id}")

    return min(
        word_id * NUM_BARRELS // vocab_size,
        NUM_BARRELS - 1
    )

# function to parse a line from inverted index and extract postings
def parse_postings(line):
    parts = line.rstrip(b"\r\n").split(b"\t", 1)

    if len(parts) != 2: # Check if line is separated by a tab
        raise ValueError("Invalid inverted index line")

    text = parts[1]

    if not text:
        return []

    postings = []

    for item in text.split(b", "):
        values = item.split(b":")

        if len(values) != 4:
            raise ValueError("Invalid posting format")

        doc_id, tf, af, uf = map(int, values)
        # Validating ranges of doc_id, title frequency, abstract frequency and author frequency
        if not (0 <= doc_id <= 0xFFFFFFFF):
            raise ValueError(f"Document ID out of range: {doc_id}")

        if not (0 <= tf <= 0xFFFF):
            raise ValueError(f"Title frequency out of range: {tf}")

        if not (0 <= af <= 0xFFFF):
            raise ValueError(f"Abstract frequency out of range: {af}")

        if not (0 <= uf <= 0xFFFF):
            raise ValueError(f"Author frequency out of range: {uf}")

        postings.append((doc_id, tf, af, uf))

    return postings

# cleaning up old barrels and offsets before building new ones
def clean_old_barrels():
    BARREL_DIR.mkdir(parents=True, exist_ok=True)

    for path in BARREL_DIR.glob("barrel_*.bin"):
        path.unlink()

    if OFFSETS.exists():
        OFFSETS.unlink()

# Main function to build barrels from the inverted index
def build_barrels():
    start = time.perf_counter()
    # Check if source files exist
    if not SOURCE.exists():
        raise FileNotFoundError(f"Missing source index: {SOURCE}")

    if not LEXICON.exists():
        raise FileNotFoundError(f"Missing lexicon: {LEXICON}")

    with open(LEXICON, encoding="utf-8") as f:
        vocab_size = len(json.load(f))

    if vocab_size == 0:
        raise ValueError("Lexicon is empty")

    clean_old_barrels()

    offsets = {}
    files = {}
    previous_word_id = -1

    # Read the inverted index line by line, parse postings and write them to barrel files
    try:
        with open(SOURCE, "rb") as src:
            with ExitStack() as stack:
                # Open all barrel files in write binary mode and manage them with ExitStack
                for line in src:
                    if not line.strip():
                        continue

                    word_id = int(line.split(b"\t", 1)[0])
                    # Validate that word IDs are in ascending order and without duplicates beccause inverted index should be sorted by word ID
                    if word_id <= previous_word_id:
                        raise ValueError(
                            "Word IDs must be in ascending order "
                            "without duplicates"
                        )

                    previous_word_id = word_id
                    # Determine which barrel the current word ID belongs to by using barrel_of function and total vocabulary size
                    bid = barrel_of(word_id, vocab_size)

                    if bid not in files:
                        path = BARREL_DIR / f"barrel_{bid:02}.bin"
                        files[bid] = stack.enter_context(open(path, "wb"))

                    out = files[bid]

                    offset = out.tell()

                    postings = parse_postings(line)

                    previous_doc_id = -1
                    # Validate that postings are in ascending order of document IDs
                    for doc_id, tf, af, uf in postings:

                        if doc_id <= previous_doc_id:
                            raise ValueError(
                                f"Postings for word {word_id} "
                                "are not in ascending doc_id order"
                            )

                        previous_doc_id = doc_id
                        # Write posting to the barrel file in binary format using struct packing
                        out.write(POSTING.pack(doc_id, tf, af, uf))

                    offsets[str(word_id)] = [
                        bid,
                        offset,
                        len(postings)
                    ]
        # Save the offsets metadata to a JSON file for later retrieval
        with open(OFFSETS, "w", encoding="utf-8") as f:
            json.dump(offsets, f)

    except Exception:
        for path in BARREL_DIR.glob("barrel_*.bin"):
            path.unlink()

        if OFFSETS.exists():
            OFFSETS.unlink()

        raise

    elapsed = time.perf_counter() - start
    # printing build results 
    print("\n========== BUILD RESULTS ==========")
    print(f"Words indexed: {len(offsets)}")
    print(f"Barrels created: {len(files)}")
    print(f"Build time: {elapsed:.3f} seconds")

    total_size = 0

    print("\nIndividual barrel sizes:")

    for bid in sorted(files):
        path = BARREL_DIR / f"barrel_{bid:02}.bin"
        size = path.stat().st_size
        total_size += size

        print(f"Barrel {bid:02}: {size / 1024:.2f} KB")

    print(f"\nTotal binary storage: {total_size / 1024:.2f} KB")
    print(f"Offset metadata: {OFFSETS.stat().st_size / 1024:.2f} KB")
    print(
        f"Total storage including offsets: "
        f"{(total_size + OFFSETS.stat().st_size) / 1024:.2f} KB"
    )

# Class to read postings from barrels using offsets metadata
# It will be used for verification and retrieval of postings for a given word ID
class BarrelReader:

    def __init__(self):
        if not OFFSETS.exists():
            raise FileNotFoundError(
                "Barrel offsets not found. Build barrels first."
            )

        with open(OFFSETS, encoding="utf-8") as f:
            self.offsets = json.load(f)
    # Method to retrieve postings for a specific word ID from appropriate barrel file
    def get_postings(self, word_id):
        """Return posting tuples in document order for barrel verification."""
        return list(POSTING.iter_unpack(self._read(word_id)))

    def get_columns(self, word_id):
        """Read the four fields directly from the same bytes for scoring."""
        rows = np.frombuffer(self._read(word_id), dtype=POSTING_TYPE)
        return tuple(rows[name] for name in POSTING_TYPE.names)

    def _read(self, word_id):

        entry = self.offsets.get(str(word_id))

        if entry is None:
            return b""

        bid, offset, count = entry
        # Validate that the barrel ID is within the valid range
        path = BARREL_DIR / f"barrel_{bid:02}.bin"

        # Validate that the barrel file exists
        with open(path, "rb") as f: 
            f.seek(offset)
            data = f.read(count * POSTING.size)

        expected_size = count * POSTING.size
        # If the size of data read does not match expected size raise an IOError indicating incomplete barrel data
        if len(data) != expected_size:
            raise IOError(
                f"Incomplete barrel data for word ID {word_id}"
            )

        return data

# Function to verify that the postings stored in barrels match the original inverted index
def verify_barrels():
    print("\n========== VERIFYING BARRELS ==========")

    reader = BarrelReader()

    verified = 0

    with open(SOURCE, "rb") as src:

        for line in src:
            if not line.strip():
                continue

            word_id = int(line.split(b"\t", 1)[0])

            original = parse_postings(line)
            stored = reader.get_postings(word_id)
            # Compare the original postings with the stored postings retrieved from barrels
            # If they do not match raise a ValueError indicating verification failure for that word ID
            if original != stored:
                raise ValueError(
                    f"Verification failed for word ID {word_id}"
                )

            verified += 1

    if verified != len(reader.offsets):
        raise ValueError("Word count does not match offset metadata")

    print(f"All {verified} word IDs verified successfully!")
    print("All posting lists match the original inverted index.")


if __name__ == "__main__":
    import sys
    if "verify" in sys.argv:
        verify_barrels()
    else:
        build_barrels()
