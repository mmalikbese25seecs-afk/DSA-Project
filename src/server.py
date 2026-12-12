# Backend API: connects the search code to the pages in frontend/
import json
import re
import threading
import time

from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

import hybrid_search
from add_paper import NewPapers
from autocomplete import Autocomplete
from search import split_authors

PAGE_SIZE = 10
hybrid_search.TOP_K = 100   # keep up to 100 results so there are several pages

# everything is loaded once, when the server starts
engine = hybrid_search.HybridSearch()
new_papers = NewPapers(engine)
metadata = engine.keyword.metadata
lock = threading.Lock()     # one search or add at a time

# ---------- trie built from paper titles (including newly added ones) ----------
suggester = Autocomplete()
suggester.add_titles(paper["title"] for paper in metadata.values())

app = FastAPI()


@app.get("/search")
def search(q: str, page: int = 1):
    start = time.perf_counter()
    with lock:
        matches = engine.search(q.strip())

    page = max(1, page)
    first = (page - 1) * PAGE_SIZE
    results = []

    for doc_id, _ in matches[first:first + PAGE_SIZE]:
        paper = metadata[doc_id]
        results.append({
            "id": paper["id"],
            "title": paper["title"],
            "abstract": paper["snippet"],
            "authors": split_authors(paper["authors"]),
            "categories": paper["categories"],
            "date": str(paper.get("update_date") or paper.get("year") or ""),
        })

    return {
        "results": results,
        "total": len(matches),
        "page_size": PAGE_SIZE,
        "time_ms": round((time.perf_counter() - start) * 1000),
    }


@app.get("/autocomplete")
def autocomplete(prefix: str):
    return {"suggestions": suggester.suggest(prefix.strip())}


def add_papers(papers):
    try:
        with lock:
            ids = new_papers.add(papers)
    except ValueError as error:
        raise HTTPException(400, str(error))

    # make new title words available to autocomplete
    with lock:
        suggester.add_titles(str(paper.get("title", "")) for paper in papers)

    return {"status": "indexed", "doc_id": ids[0], "added": len(ids)}


def read_text(upload):
    try:
        return upload.file.read().decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(400, "The file must be UTF-8 text.")


@app.post("/add/manual")
def add_manual(paper: dict = Body(...)):
    return add_papers([paper])


@app.post("/add/json")
def add_json(file: UploadFile = File(...)):
    text = read_text(file)
    try:
        try:
            data = json.loads(text)           # one paper or a list
        except json.JSONDecodeError:          # JSONL: one paper per line
            data = [json.loads(line) for line in text.splitlines() if line.strip()]
    except json.JSONDecodeError:
        raise HTTPException(400, "The file is not valid JSON.")

    return add_papers(data if isinstance(data, list) else [data])


@app.post("/add/text")
def add_text(file: UploadFile = File(...)):
    # first line is the title, the rest is the abstract
    title, _, abstract = read_text(file).strip().partition("\n")
    return add_papers([{"title": title, "abstract": abstract}])


# serve the web pages (keep this last, so the routes above are matched first)
app.mount("/", StaticFiles(directory=hybrid_search.semantic.BASE / "frontend", html=True))