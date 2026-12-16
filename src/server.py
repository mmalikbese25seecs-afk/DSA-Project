# Backend API: connects the search code to the pages in frontend/
import json
from contextlib import asynccontextmanager
from threading import Lock
from typing import Literal

from fastapi import Body, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.staticfiles import StaticFiles

from add_paper import NewPapers, lock_upload_file
from autocomplete import Autocomplete
from search import BASE, SearchEngine, split_authors
from semantic_search import GLOVE, SemanticIndex

PAGE_SIZE = 10
suggest_lock = Lock()


@asynccontextmanager
async def lifespan(app):
    # Keep one writer for the upload file, including terminal additions.
    with lock_upload_file():
        engine = SearchEngine()
        if GLOVE.is_file():
            engine.semantic = SemanticIndex(engine.metadata)
        app.state.papers = NewPapers(engine)
        app.state.suggester = Autocomplete()
        app.state.suggester.add_titles(
            paper["title"] for paper in app.state.papers.engine.metadata.values()
        )
        yield


app = FastAPI(lifespan=lifespan)


@app.get("/search")
def search(q: str, page: int = Query(1, ge=1),
           mode: Literal["keyword", "semantic"] = "keyword"):
    # Use one copy of the indexes for the entire request.
    engine = app.state.papers.engine
    target = engine.semantic if mode == "semantic" else engine
    if target is None:
        raise HTTPException(503, "Semantic search needs data/glove.6B.100d.txt. Add the file and restart.")
    response = target.search(q, page=page, page_size=PAGE_SIZE)
    results = []

    for item in response["results"]:
        paper = engine.metadata[item["doc_id"]]
        results.append({
            "doc_id": item["doc_id"],
            "id": paper["id"],
            "title": paper["title"],
            "abstract": paper["snippet"],
            "authors": split_authors(paper["authors"]),
            "categories": paper["categories"],
            "year": paper.get("year"),
            "update_date": paper.get("update_date"),
            "n_versions": paper.get("n_versions"),
            "date": str(paper.get("update_date") or paper.get("year") or ""),
            **({"similarity": item["score"]} if mode == "semantic" else {}),
        })

    return {
        "mode": mode,
        "results": results,
        "total": response["total"],
        "page_size": response["page_size"],
        "time_ms": round(response["time_ms"]),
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
