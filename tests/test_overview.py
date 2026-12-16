import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from overview import extract


class OverviewTests(unittest.TestCase):
    def test_sources_and_duplicates(self):
        texts = [
            "Graph networks connect objects and model relationships across large datasets.",
            "Graph networks connect objects and model relationships across large datasets.",
            "Graph attention models assign different weights to neighboring vertices.",
            "Graph learning supports molecular classification and drug discovery.",
        ]
        papers = [dict(doc_id=i, abstract=t, title="Graph models") for i, t in enumerate(texts)]
        rows = extract("graph", papers)
        self.assertEqual(len(rows), 3)
        self.assertEqual(len({r["sentence"] for r in rows}), 3)
        for row in rows:
            self.assertEqual(row["sentence"], texts[row["doc_id"]])

    def test_no_invented_text(self):
        self.assertEqual(extract("test", []), [])
        self.assertEqual(extract("test", [dict(doc_id=1, title="Test", abstract="Missing")]), [])
