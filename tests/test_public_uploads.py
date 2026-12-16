import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import server
from fastapi import HTTPException, Request


class PublicUploads(unittest.TestCase):
    def setUp(self):
        server.upload_times.clear()
        self.addCleanup(server.upload_times.clear)

    def send(self, length, endpoint="/add/json"):
        headers = [] if length is None else [(b"content-length", str(length).encode())]
        request = Request({"type": "http", "path": endpoint, "method": "POST", "headers": headers})
        downstream = AsyncMock(return_value=server.JSONResponse({}))
        return asyncio.run(server.limit_uploads(request, downstream)).status_code

    def test_body_limit(self):
        self.assertEqual(self.send(None), 411)
        self.assertEqual(self.send(128 * 1024 + 1), 413)
        self.assertEqual(self.send(128 * 1024), 200)

    def test_shared_window(self):
        with patch.object(server.time, "monotonic", return_value=100):
            for _ in range(10):
                self.assertEqual(self.send(32), 200)
            self.assertEqual(self.send(32, "/add/text"), 429)
        with patch.object(server.time, "monotonic", return_value=160):
            self.assertEqual(self.send(32), 200)

    def test_batch_limit(self):
        for batch in ([{}] * 11, [{"title": "a" * 501}]):
            with self.assertRaises(HTTPException) as error:
                server.add_papers(batch)
            self.assertEqual(error.exception.status_code, 413)

    def test_invalid_ranking_metadata(self):
        for fields in ({"year": "NaN"}, {"n_versions": "inf"}, {"update_date": {}}):
            with self.assertRaises(HTTPException) as error:
                server.add_papers([fields])
            self.assertEqual(error.exception.status_code, 400)
