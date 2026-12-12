# Adds new papers and makes them searchable without rebuilding the barrels
import json
from collections import Counter
from datetime import date

import numpy as np

import semantic_search as semantic
from preprocess import preprocess_doc

NEW_PAPERS = semantic.BASE / "index" / "new_papers.jsonl"


def as_text(value, separator):
    """Accept either a list (web form) or a string (dataset format)."""
    if isinstance(value, list):
        value = separator.join(str(v).strip() for v in value)
    return " ".join(str(value or "").split())


class NewPapers:
    """Small in-memory index that sits beside the barrels."""

    def __init__(self, engine):
        self.engine = engine             # the HybridSearch object
        self.keyword = engine.keyword
        self.postings = {}               # word_id -> [(doc_id, tf, af, uf)]

        self.known_ids = {p["id"] for p in self.keyword.metadata.values()}
        self.next_doc = max(self.keyword.metadata) + 1
        self.next_word = max(self.keyword.lexicon.values()) + 1

        # keyword search now reads from the barrels AND from this index
        self.barrels = self.keyword.reader
        self.keyword.reader = self

        # load papers added before the server was restarted
        if NEW_PAPERS.exists():
            with open(NEW_PAPERS, encoding="utf-8") as file:
                self._index([json.loads(line) for line in file if line.strip()])

    def get_postings(self, word_id):
        return self.barrels.get_postings(word_id) + self.postings.get(word_id, [])

    def _clean(self, raw):
        """Fill in the dataset fields. Only title and abstract are required."""
        if not isinstance(raw, dict):
            raise ValueError("Each paper must be a JSON object.")

        record = {
            "id": str(raw.get("id") or "").strip(),
            "title": as_text(raw.get("title"), " "),
            "abstract": as_text(raw.get("abstract"), " "),
            "authors": as_text(raw.get("authors"), ", "),
            "categories": as_text(raw.get("categories"), " ").replace(",", " "),
            "year": raw.get("year") or date.today().year,
            "update_date": raw.get("update_date") or date.today().isoformat(),
            "n_versions": raw.get("n_versions") or 1,
        }

        if not record["title"] or not record["abstract"]:
            raise ValueError("Title and abstract are required.")

        if preprocess_doc({**record, "id": "check"}) is None:
            raise ValueError("The abstract has no searchable words.")

        return record

    def add(self, raw_papers):
        """Check every paper first, then save and index them."""
        records = [self._clean(raw) for raw in raw_papers]

        if not records:
            raise ValueError("No papers found.")

        seen = set(self.known_ids)
        number = self.next_doc

        for record in records:
            record["id"] = record["id"] or f"new-{number}"
            if record["id"] in seen:
                raise ValueError(f"Paper {record['id']} already exists.")
            seen.add(record["id"])
            number += 1

        NEW_PAPERS.parent.mkdir(parents=True, exist_ok=True)
        with open(NEW_PAPERS, "a", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")

        self._index(records)
        return [record["id"] for record in records]

    def _index(self, records):
        if not records:
            return

        vectors, vector_ids = [], []
        lexicon = self.keyword.lexicon

        for record in records:
            doc_id = self.next_doc
            self.next_doc += 1
            doc = preprocess_doc(record)

            # ---------- keyword index ----------
            title = Counter(doc["title_tokens"])
            abstract = Counter(doc["abstract_tokens"])
            authors = Counter(doc["author_tokens"])

            for word in set(title) | set(abstract) | set(authors):
                if word not in lexicon:
                    lexicon[word] = self.next_word
                    self.next_word += 1

                self.postings.setdefault(lexicon[word], []).append(
                    (doc_id, title[word], abstract[word], authors[word])
                )

            # ---------- metadata ----------
            text = record["abstract"]
            if len(text) > 300:
                text = text[:300].rsplit(" ", 1)[0] + "..."

            self.keyword.metadata[doc_id] = {
                "id": record["id"],
                "title": record["title"],
                "authors": record["authors"],
                "snippet": text,
                "categories": record["categories"].split(),
                "year": record["year"],
                "update_date": record["update_date"],
                "n_versions": record["n_versions"],
            }
            self.known_ids.add(record["id"])

            # ---------- semantic vector ----------
            vector = semantic.embed(
                record["title"] + " " + record["abstract"],
                self.engine.words, self.engine.matrix, self.engine.idf,
            )
            if vector is not None:
                vectors.append(vector.astype(np.float32))
                vector_ids.append(doc_id)

        if vectors:
            self.engine.vectors = np.vstack([self.engine.vectors, *vectors])
            self.engine.ids = np.append(self.engine.ids, vector_ids)

        self.keyword.num_docs = len(self.keyword.metadata)
        self.keyword.boost = self.keyword._build_boosts()