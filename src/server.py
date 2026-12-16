# Backend API: connects the search code to the pages in frontend/
import json
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from functools import lru_cache
from threading import Lock
from typing import Literal
from weakref import ref

from fastapi import Body, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from add_paper import NewPapers, lock_upload_file
from autocomplete import Autocomplete
from overview import extract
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
        if os.getenv("PAPERTRAIL_PREBUILT") == "1":
            engine.semantic = SemanticIndex(engine.metadata, prebuilt=True)
        elif GLOVE.is_file():
            engine.semantic = SemanticIndex(engine.metadata)
        app.state.papers = NewPapers(engine)
        del engine  # allow the original snapshot to be released after uploads
        app.state.suggester = Autocomplete()
        app.state.suggester.add_titles(
            paper["title"] for paper in app.state.papers.engine.metadata.values()
        )
        yield


app = FastAPI(title="ScholarSearch", lifespan=lifespan)

# One worker serves the demo. A site-wide cap also covers clients behind proxies.
upload_times = deque()
MAX_REQUEST = 128 * 1024


@app.middleware("http")
async def limit_uploads(request: Request, call_next):
    if request.method == "POST" and request.url.path.startswith("/add/"):
        size = request.headers.get("content-length")
        if size is None or "transfer-encoding" in request.headers:
            return JSONResponse({"detail": "A fixed upload size is required."}, status_code=411)
        if not size.isdecimal() or len(size) > 10 or int(size) > MAX_REQUEST:
            return JSONResponse({"detail": "Upload requests must fit within 128 KiB."}, status_code=413)
        now = time.monotonic()
        while upload_times and upload_times[0] <= now - 60:
            upload_times.popleft()
        if len(upload_times) >= 10:
            return JSONResponse({"detail": "Upload limit reached. Try again in a minute."},
                                status_code=429, headers={"Retry-After": "60"})
        upload_times.append(now)
    return await call_next(request)


@lru_cache(maxsize=256)
def ranked_block(engine_ref, mode, query, offset):
    """Cache IDs and scores for ten pages without keeping old indexes alive."""
    engine = engine_ref()
    if mode == "semantic":
        ranked = engine.semantic.rank(query)
        return len(ranked), ranked
    return engine.rank(query, offset, BLOCK_SIZE, PAGE_SIZE)


@app.get("/search")
def search(q: str = Query(..., max_length=512), page: int = Query(1, ge=1),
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


@lru_cache(maxsize=128)
def overview_for(engine_ref, query, ids):
    engine = engine_ref()
    papers = [engine.get_document(doc) for doc in ids]
    return extract(query, [p for p in papers if p])


@app.get("/overview")
def overview(q: str = Query(..., max_length=512), ids: list[int] = Query(..., max_length=6)):
    engine = app.state.papers.engine
    return overview_for(ref(engine), q.lower(), tuple(dict.fromkeys(ids)))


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
    if len(papers) > 10:
        raise HTTPException(413, "Upload at most 10 papers at once.")
    for paper in papers:
        if isinstance(paper, dict):
            for key, limit in (("title", 500), ("abstract", 12000), ("authors", 3000),
                               ("categories", 500), ("id", 200), ("year", 10),
                               ("update_date", 32), ("n_versions", 10)):
                if len(str(paper.get(key, ""))) > limit:
                    raise HTTPException(413, f"{key} exceeds {limit} characters.")
            for key in ("year", "n_versions"):
                value = paper.get(key)
                if value is not None and value != "" and not str(value).isdecimal():
                    raise HTTPException(400, f"{key} must be a whole number.")
            if paper.get("update_date") is not None and not isinstance(paper["update_date"], str):
                raise HTTPException(400, "update_date must be a string.")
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
