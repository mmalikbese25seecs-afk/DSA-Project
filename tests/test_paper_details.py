"""Check search previews and full papers without using the real indexes."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import add_paper
import barrels
import build_metadata
import search
import server


class PaperDetailsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.paper = {
            "id": "test-1", "title": "Graph models",
            "authors": "A. Ali, B. Khan, C. Lee and D. García",
            "abstract": "Graph models " * 40 + "end of abstract.",
            "categories": ["cs.LG", "cs.AI"], "year": 2022,
            "update_date": "2024-03-10", "n_versions": 3,
        }
        data = root / "papers.jsonl"
        line = json.dumps({**self.paper, "categories": "cs.LG cs.AI"}, ensure_ascii=False).encode()
        data.write_bytes(b"{}\n" + line)
        self.enterContext(patch.object(build_metadata, "DATA", data))
        self.enterContext(patch.object(add_paper, "NEW_PAPERS", root / "added.jsonl"))
        metadata = {**self.paper, "snippet": build_metadata.make_snippet(self.paper["abstract"])}
        del metadata["abstract"]
        files = {search.LEXICON: {}, search.METADATA: {"2": metadata},
                 search.DOC_OFFSETS: {"2": [3, len(line)]}}
        offsets = root / "offsets.json"
        offsets.write_text("{}")
        self.enterContext(patch.multiple(barrels, BARREL_DIR=root, OFFSETS=offsets))
        with patch.object(search, "load_json", side_effect=files.get):
            self.papers = add_paper.NewPapers(search.SearchEngine())
        self.enterContext(patch.object(server.app.state, "papers", self.papers, create=True))
        self.enterContext(patch.object(server.app.state, "suggester", server.Autocomplete(), create=True))
        server.ranked_block.cache_clear()
        self.addCleanup(server.ranked_block.cache_clear)

    def test_barrel_and_upload_use_the_same_columns(self):
        engine = self.papers.engine
        engine.lexicon["graph"] = 0
        engine.reader.offsets["0"] = [0, 0, 1]
        (barrels.BARREL_DIR / "barrel_00.bin").write_bytes(barrels.POSTING.pack(2, 1, 40, 0))
        self.assertEqual(engine.reader.get_postings(0), [(2, 1, 40, 0)])
        self.assertEqual(server.search("graph", 1)["total"], 1)
        server.add_papers([{**self.paper, "id": "second"}])
        rows = server.search("graph", 1)["results"]
        self.assertEqual([r["doc_id"] for r in rows], [2, 3])

    def test_cache_reuse_and_page_boundaries(self):
        self.papers.add([{**self.paper, "id": str(i)} for i in range(101)])
        first = server.search(" Graph ", 1)
        second = server.search("GRAPH", 2)
        self.assertEqual(server.ranked_block.cache_info().hits, 1)
        self.assertEqual(first["results"][0]["id"], "0")
        self.assertEqual(second["results"][0]["id"], "10")
        self.assertEqual(server.search("graph", 11)["results"][0]["id"], "100")
        self.assertEqual(server.ranked_block.cache_info().misses, 2)

    def test_upload_replaces_cached_empty_result(self):
        self.assertEqual(server.search("graph", 1)["total"], 0)
        self.assertEqual(server.search("graph", 1)["total"], 0)
        old = self.papers.engine
        server.add_papers([{**self.paper, "id": "new"}])
        self.assertEqual(server.ranked_block.cache_info().currsize, 0)
        # A late request for the old index cannot overwrite the new result.
        server.ranked_block(server.ref(old), "keyword", "graph", 0)
        self.assertEqual(server.search("graph", 1)["total"], 1)
        self.assertEqual(server.search("author:khan", 1)["total"], 1)
        self.assertEqual(server.search("author:ali khan", 1)["total"], 0)
        self.assertIn("graph", server.autocomplete("gra")["suggestions"])

    def test_cache_is_bounded(self):
        for i in range(270):
            server.search("missing" + str(i), 1)
        self.assertEqual(server.ranked_block.cache_info().currsize, 256)
        server.search("x" * 513, 1)
        self.assertEqual(server.ranked_block.cache_info().misses, 270)

    def test_partial_matches_use_page_size(self):
        papers = [{**self.paper, "id": str(i)} for i in range(10)]
        self.papers.add(papers[:9] + [{**self.paper, "id": "partial", "title": "Graph", "abstract": "graph"}])
        self.assertEqual(server.search("graph models", 1)["total"], 10)
        self.papers.add(papers[9:])
        self.assertEqual(server.search("graph models", 1)["total"], 10)
        self.assertEqual(server.search("graph models", 2)["results"], [])

    def test_full_record_from_offset(self):
        self.assertEqual(server.paper_details(2), {**self.paper, "doc_id": 2})

    def test_uploaded_paper_from_search(self):
        paper = {**self.paper, "id": "test-2"}
        self.papers.add([paper])
        preview = server.search("graph", page=1)["results"][0]
        self.assertEqual(len(preview["authors"]), 4)
        self.assertLess(len(preview["abstract"]), len(paper["abstract"]))
        for field in ("year", "update_date", "n_versions"):
            self.assertEqual(preview[field], paper[field])
        self.assertEqual(server.paper_details(preview["doc_id"]), {**paper, "doc_id": 3})

    def test_unknown_paper(self):
        with self.assertRaises(server.HTTPException) as error:
            server.paper_details(99)
        self.assertEqual(error.exception.status_code, 404)
