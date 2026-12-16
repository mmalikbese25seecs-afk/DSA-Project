"""Small, deterministic tests without the real dataset or downloaded embeddings."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import semantic_search as semantic


class SemanticTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        paths = patch.multiple(semantic, DATASET=root/"records.jsonl", METADATA=root/"meta.json",
                               GLOVE=root/"vectors.txt", INDEX=root/"cache.npz", DIMENSIONS=2)
        paths.start()
        self.addCleanup(paths.stop)
        # Non-collinear vectors keep car and bus distinct after mean centering.
        semantic.GLOVE.write_text("car 1 0\nautomobile 1 0.06\nbus 0.9 0.4\nsea 0 1\n")
        records = [{"id": str(i), "title": title, "abstract": ""}
                   for i, title in enumerate(["car", "unknown", "sea", "bus"], 1)]
        self.metadata = {i: record for i, record in enumerate(records, 1)}
        semantic.METADATA.write_text(json.dumps(self.metadata))
        semantic.DATASET.write_text("".join(json.dumps(r)+"\n" for r in records))
        self.index = semantic.SemanticIndex(self.metadata)

    def test_synonym_and_cosine(self):
        result = self.index.search("automobile")["results"]
        self.assertEqual([r["doc_id"] for r in result], [1, 4])
        q = np.array([1, 0.06]) - self.index.center
        car = np.array([1, 0]) - self.index.center
        expected = np.dot(car, q) / (np.linalg.norm(car) * np.linalg.norm(q))
        self.assertAlmostEqual(result[0]["score"], expected, places=5)

    def test_unknown_terms_and_pagination(self):
        for query in ("", "the and", "zzzz"):
            self.assertEqual(self.index.search(query)["total"], 0)
        page = self.index.search("automobile zzzz", page=2, page_size=1)
        self.assertEqual(page["results"][0]["doc_id"], 4)
        self.assertEqual(self.index.search("car", page=3, page_size=1)["results"], [])

    def test_upload_preserves_old_snapshot(self):
        updated = self.index.with_documents([(5, {"title": "automobile"}), (6, {"title": "zzz"})])
        self.assertEqual(updated.search("automobile")["results"][0]["doc_id"], 5)
        self.assertEqual(self.index.search("automobile")["total"], 2)
        self.assertEqual(updated.search("automobile")["total"], 3)

    def test_equal_scores_at_cutoff_keep_document_order(self):
        self.index.ids = np.arange(1, 151)
        self.index.vectors = np.tile(self.index.unit_vector(["car"]), (150, 1))
        self.assertEqual([doc for doc, _ in self.index.rank("car")], list(range(1, 101)))
        self.assertEqual(self.index.search("car", page=11)["results"], [])

    def test_cache_reuse_and_rebuild(self):
        with patch.object(semantic, "build_index", wraps=semantic.build_index) as build:
            semantic.SemanticIndex(self.metadata)
            build.assert_not_called()
            with semantic.GLOVE.open("a") as f:
                f.write("vehicle 1 0\n")
            refreshed = semantic.SemanticIndex(self.metadata)
            build.assert_called_once()
            self.assertEqual(refreshed.search("vehicle")["results"][0]["doc_id"], 1)


if __name__ == "__main__":
    unittest.main()
