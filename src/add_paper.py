# Add new papers beside the existing indexes
import json
import os
import shutil
import sys
from collections import Counter
from contextlib import contextmanager
from copy import copy
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from uuid import uuid4

import numpy as np

from build_metadata import field_lengths
from preprocess import content_text, preprocess_doc

NEW_PAPERS = Path(os.getenv("PAPERTRAIL_UPLOAD_DIR", Path(__file__).parent.parent / "index")) / "new_papers.jsonl"


def as_text(value, separator=" "):
    """Accept a list from the web form or a string from the dataset."""
    if isinstance(value, list):
        value = separator.join(str(item) for item in value)
    return " ".join(str(value or "").split())


class AddedPostings:

    def __init__(self, barrels, postings):
        self.barrels = barrels
        self.postings = postings

    def get_postings(self, word_id):
        return self.barrels.get_postings(word_id) + list(self.postings.get(word_id, ()))

    def get_columns(self, word_id):
        columns = self.barrels.get_columns(word_id)
        added = self.postings.get(word_id)
        if not added:
            return columns
        return tuple(np.concatenate((column, extra))
                     for column, extra in zip(columns, zip(*added)))


class NewPapers:

    def __init__(self, engine):
        self.engine = engine
        self.barrels = engine.reader
        self.known_ids = {paper["id"] for paper in engine.metadata.values()}
        self.next_doc = max(engine.metadata, default=0) + 1
        self.lock = Lock()   # only additions need to wait for each other

        # Rebuild the extra postings from papers saved before the last restart.
        if NEW_PAPERS.exists():
            with NEW_PAPERS.open(encoding="utf-8") as file:
                papers = [json.loads(line) for line in file if line.strip()]
            if papers:
                self._add(papers, save=False)

    def add(self, papers):
        with self.lock:
            maximum = int(os.getenv("PAPERTRAIL_MAX_ADDED", "0"))
            if maximum and len(self.engine.added_documents) + len(papers) > maximum:
                raise ValueError("The demo has reached its storage limit for added papers.")
            return self._add(papers, save=True)

    def _add(self, papers, save):
        if not papers:
            raise ValueError("No papers found.")

        # ---------- validate the whole batch ----------
        records = []
        seen = set()
        today = date.today()

        for paper in papers:
            if not isinstance(paper, dict):
                raise ValueError("Each paper must be a JSON object.")

            paper_id = str(paper.get("id") or "").strip() or f"new-{uuid4().hex}"
            if paper_id in seen or paper_id in self.known_ids:
                raise ValueError(f"Paper {paper_id} already exists.")

            record = {
                "id": paper_id,
                "title": as_text(paper.get("title")),
                "abstract": as_text(paper.get("abstract")),
                "authors": as_text(paper.get("authors"), ", "),
                "categories": as_text(paper.get("categories")).replace(",", " "),
                "year": paper.get("year") or today.year,
                "update_date": paper.get("update_date") or today.isoformat(),
                "n_versions": paper.get("n_versions") or 1,
            }
            if not record["title"] or not record["abstract"]:
                raise ValueError("Title and abstract are required.")
            doc = preprocess_doc(record)
            if doc is None:
                raise ValueError("The abstract has no searchable words.")

            seen.add(paper_id)
            records.append((record, doc))

        # ---------- build a new copy while searches use the current one ----------
        keyword = copy(self.engine)
        keyword.lexicon = keyword.lexicon.copy()
        keyword.metadata = keyword.metadata.copy()
        keyword.content = keyword.content.copy()
        keyword.added_documents = keyword.added_documents.copy()
        postings = {}
        if isinstance(keyword.reader, AddedPostings):
            postings = keyword.reader.postings.copy()
        keyword.reader = AddedPostings(self.barrels, postings)

        next_word = max(keyword.lexicon.values(), default=-1) + 1
        new_postings = {}

        for doc_id, (record, doc) in enumerate(records, start=self.next_doc):
            # Count each field separately, just like the original forward index.
            title = Counter(doc["title_tokens"])
            abstract = Counter(doc["abstract_tokens"])
            authors = Counter(doc["author_tokens"])

            for word in sorted(title.keys() | abstract.keys() | authors.keys()):
                if word not in keyword.lexicon:
                    keyword.lexicon[word] = next_word
                    next_word += 1
                word_id = keyword.lexicon[word]
                posting = (doc_id, title[word], abstract[word], authors[word])
                new_postings.setdefault(word_id, []).append(posting)

            keyword.added_documents[doc_id] = {**record, "categories": doc["categories"]}
            keyword.content[doc_id] = content_text(record)
            summary = keyword.added_documents[doc_id].copy()
            snippet = summary.pop("abstract")
            if len(snippet) > 300:
                snippet = snippet[:300].rsplit(" ", 1)[0] + "..."
            keyword.metadata[doc_id] = {
                **summary,
                "snippet": snippet,
                **field_lengths(doc),
            }

        for word_id, added in new_postings.items():
            postings[word_id] = postings.get(word_id, ()) + tuple(added)

        keyword.refresh_ranking_stats()
        if keyword.semantic is not None:
            keyword.semantic = keyword.semantic.with_documents(
                (doc_id, record) for doc_id, (record, _) in enumerate(records, self.next_doc)
            )

        papers = [record for record, _ in records]
        if save:
            self._save(papers)

        # Publish only after indexing and saving the whole batch succeeds.
        self.known_ids.update(seen)
        self.next_doc += len(papers)
        self.engine = keyword
        return papers

    def _save(self, papers):
        """Replace the JSONL file after the whole batch has been written."""
        NEW_PAPERS.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=NEW_PAPERS.parent, delete=False) as file:
            temp = Path(file.name)
            try:
                if NEW_PAPERS.exists():
                    with NEW_PAPERS.open("rb") as previous:
                        shutil.copyfileobj(previous, file)
                        if previous.tell():
                            previous.seek(-1, os.SEEK_END)
                            if previous.read(1) != b"\n":
                                file.write(b"\n")
                for paper in papers:
                    line = json.dumps(paper, ensure_ascii=False) + "\n"
                    file.write(line.encode("utf-8"))
                file.flush()
                os.fsync(file.fileno())
                file.close()
                temp.replace(NEW_PAPERS)
            finally:
                temp.unlink(missing_ok=True)


@contextmanager
def lock_upload_file():
    """Give each terminal command a fresh view before it saves a batch."""
    NEW_PAPERS.parent.mkdir(parents=True, exist_ok=True)
    with NEW_PAPERS.with_suffix(".lock").open("a+b") as file:
        if os.name == "nt":
            import msvcrt
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(file.fileno(), fcntl.LOCK_EX)
        yield   # closing the file also releases the lock


if __name__ == "__main__":
    from search import SearchEngine

    if len(sys.argv) != 2:
        raise SystemExit("Usage: python src/add_paper.py paper.json")

    try:
        with open(sys.argv[1], encoding="utf-8-sig") as file:
            papers = json.load(file)
        if not isinstance(papers, list):
            papers = [papers]

        with lock_upload_file():
            added = NewPapers(SearchEngine()).add(papers)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Could not add papers: {error}") from error

    for paper in added:
        print(f"Added paper: {paper['id']}")
