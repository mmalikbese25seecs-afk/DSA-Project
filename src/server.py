# Backend API: connects the search code to the pages in frontend/
import json
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from threading import Lock
from typing import Literal
from weakref import ref

from fastapi import Body, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.staticfiles import StaticFiles

from add_paper import NewPapers, lock_upload_file
from autocomplete import Autocomplete
from search import BASE, SearchEngine, split_authors
from semantic_search import GLOVE, SemanticIndex

PAGE_SIZE = 10
BLOCK_SIZE = 10 * PAGE_SIZE
suggest_lock = Lock()


@asynccontextmanager
async def lifespan(app):
    # Keep one writer for the upload file, including terminal additions.
    with lock_upload_file():
        engine = SearchEngine()
        if GLOVE.is_file():
            engine.semantic = SemanticIndex(engine.metadata)
        app.state.papers = NewPapers(engine)
        del engine  # allow the original snapshot to be released after uploads
        app.state.suggester = Autocomplete()
        app.state.suggester.add_titles(
            paper["title"] for paper in app.state.papers.engine.metadata.values()
        )
        yield


app = FastAPI(lifespan=lifespan)


@lru_cache(maxsize=256)
def ranked_block(engine_ref, mode, query, offset):
    """Cache IDs and scores for ten pages without keeping old indexes alive."""
    engine = engine_ref()
    if mode == "semantic":
        ranked = engine.semantic.rank(query)
        return len(ranked), ranked
    return engine.rank(query, offset, BLOCK_SIZE, PAGE_SIZE)


@app.get("/search")
def search(q: str, page: int = Query(1, ge=1),
           mode: Literal["keyword", "semantic"] = "keyword"):
    start = time.perf_counter()
    # Each successful upload publishes a different engine, so old results cannot match.
    engine = app.state.papers.engine
    if mode == "semantic" and engine.semantic is None:
        raise HTTPException(503, "Semantic search needs data/glove.6B.100d.txt. Add the file and restart.")

    offset = (page - 1) * PAGE_SIZE
    block = 0 if mode == "semantic" else offset // BLOCK_SIZE * BLOCK_SIZE
    query = q.strip().lower()
    # Avoid keeping unusually long queries in memory.
    lookup = ranked_block if len(query) <= 512 else ranked_block.__wrapped__
    total, ranked = lookup(ref(engine), mode, query, block)
    first = offset - block
    results = []
    for doc_id, score in ranked[first:first + PAGE_SIZE]:
        paper = engine.metadata[doc_id]
        results.append({
            "doc_id": doc_id,
            "id": paper["id"],
            "title": paper["title"],
            "abstract": paper["snippet"],
            "authors": split_authors(paper["authors"]),
            "categories": paper["categories"],
            "year": paper.get("year"),
            "update_date": paper.get("update_date"),
            "n_versions": paper.get("n_versions"),
            "date": str(paper.get("update_date") or paper.get("year") or ""),
            **({"similarity": score} if mode == "semantic" else {}),
        })

    return {
        "mode": mode,
        "results": results,
        "total": total,
        "page_size": PAGE_SIZE,
        "time_ms": round((time.perf_counter() - start) * 1000, 2),
    }


@app.get("/papers/{doc_id}")
def paper_details(doc_id: int):
    # Read the complete paper only when a search result is opened.
    paper = app.state.papers.engine.get_document(doc_id)
    if paper is None:
        raise HTTPException(404, "Paper not found.")
    return paper


@app.get("/autocomplete")
def autocomplete(prefix: str):
    with suggest_lock:
        return {"suggestions": app.state.suggester.suggest(prefix.strip())}


def add_papers(papers):
    try:
        added = app.state.papers.add(papers)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error

    ranked_block.cache_clear()
    # Make words in the newly indexed titles available to autocomplete.
    with suggest_lock:
        app.state.suggester.add_titles(paper["title"] for paper in added)

    return {"status": "indexed", "doc_id": added[0]["id"], "added": len(added)}


def read_text(upload):
    try:
        return upload.file.read().decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise HTTPException(400, "The file must be UTF-8 text.") from error


@app.post("/add/manual")
def add_manual(paper: dict = Body(...)):
    return add_papers([paper])


@app.post("/add/json")
def add_json(file: UploadFile = File(...)):
    text = read_text(file)
    try:
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            # JSONL stores one paper per line.
            data = [json.loads(line) for line in text.splitlines() if line.strip()]
    except json.JSONDecodeError as error:
        raise HTTPException(400, "The file is not valid JSON or JSONL.") from error

    return add_papers(data if isinstance(data, list) else [data])


@app.post("/add/text")
def add_text(file: UploadFile = File(...)):
    title, _, abstract = read_text(file).strip().partition("\n")
    return add_papers([{"title": title, "abstract": abstract}])


# Keep this last so the API routes are matched before the static files.
app.mount("/", StaticFiles(directory=BASE / "frontend", html=True))
