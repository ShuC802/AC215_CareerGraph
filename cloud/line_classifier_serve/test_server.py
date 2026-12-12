"""HTTP contract of the v5 classifier service, with a fake scorer instead of the model."""

import hashlib
import json
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "jd-parser"))
import cg_v5  # noqa: E402
from server import CHECKPOINTS, fetch_checkpoints, make_handler, model_version  # noqa: E402

VERSION = "careergraph-line-classifier-v5-sha256-" + "a" * 64


class FakeScorer:
    """Real line splitting, fixed scores: S is high on lines that mention Python."""

    def classify(self, text):
        return [{**{k: r[k] for k in ("n", "text", "section_heading", "sub_heading", "is_heading", "had_bullet",
                                       "ends_with_colon", "has_digit", "n_words", "src")},
                 "G": 0.0, "S": 0.95 if "Python" in r["text"] else 0.001, "I": 0.0}
                for r in cg_v5.prepare(text)]


class ServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(FakeScorer(), VERSION))
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def post(self, body, content_type="application/json"):
        request = Request(self.base + "/predict", data=body, headers={"Content-Type": content_type}, method="POST")
        try:
            with urlopen(request) as response:
                return response.status, json.load(response)
        except HTTPError as exc:
            with exc:
                return exc.code, json.load(exc)

    def test_health_metadata_and_prediction(self):
        with urlopen(self.base + "/health") as response:
            self.assertEqual(json.load(response), {"status": "ok"})
        with urlopen(self.base + "/metadata") as response:
            self.assertEqual(json.load(response), {"model": VERSION})
        text = "Requirements\n- Python and SQL\n- Strong communication"
        status, body = self.post(json.dumps({"description_text": text}).encode())
        self.assertEqual(status, 200)
        self.assertEqual(body["model"], VERSION)
        self.assertEqual([r["text"] for r in body["lines"]], ["Requirements", "Python and SQL", "Strong communication"])
        self.assertEqual(body["lines"][1]["section_heading"], "Requirements")
        self.assertEqual(body["lines"][1]["S"], 0.95)

    def test_invalid_request(self):
        self.assertEqual(self.post(b"not JSON")[0], 400)
        self.assertEqual(self.post(json.dumps({"description_text": " "}).encode())[0], 400)
        self.assertEqual(self.post(b"{}", "text/plain")[0], 415)

    def test_local_model_uri_is_used_as_is(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(fetch_checkpoints(tmp, Path(tmp, "unused")), Path(tmp))

    def test_version_changes_with_any_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for i, name in enumerate(CHECKPOINTS):
                (root / name).write_bytes(bytes([i]))
            first = model_version(root)
            self.assertRegex(first, r"^careergraph-line-classifier-v5-sha256-[0-9a-f]{64}$")
            (root / CHECKPOINTS[2]).write_bytes(b"retrained")
            self.assertNotEqual(model_version(root), first)
            self.assertNotEqual(model_version(root, "other-splitting"), model_version(root))
            self.assertEqual(len(hashlib.sha256().hexdigest()), 64)


if __name__ == "__main__":
    unittest.main()
