"""Exercise the HTTP request contract without loading the large model."""

import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from server import make_handler, model_version

VERSION = "careergraph-line-classifier-v2-sha256-" + "a" * 64


class FakeModel:
    def classify(self, text):
        return [{"line_no": 1, "text": text, "score": 0.9, "keep": True}]


class ServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(FakeModel(), VERSION))
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def post(self, body, content_type="application/json"):
        request = Request(self.base + "/predict", data=body,
                          headers={"Content-Type": content_type}, method="POST")
        try:
            with urlopen(request) as response:
                return response.status, json.load(response)
        except HTTPError as exc:
            with exc:
                return exc.code, json.load(exc)

    def test_health_and_prediction(self):
        with urlopen(self.base + "/health") as response:
            self.assertEqual(json.load(response), {"status": "ok"})
        with urlopen(self.base + "/metadata") as response:
            self.assertEqual(json.load(response), {"model": VERSION})
        status, body = self.post(json.dumps({"description_text": "Python required"}).encode())
        self.assertEqual(status, 200)
        self.assertEqual(body["model"], VERSION)
        self.assertEqual(body["lines"][0]["text"], "Python required")
        self.assertTrue(body["lines"][0]["keep"])

    def test_invalid_request(self):
        self.assertEqual(self.post(b"not JSON")[0], 400)
        self.assertEqual(self.post(json.dumps({"description_text": " "}).encode())[0], 400)
        self.assertEqual(self.post(b"{}", "text/plain")[0], 415)


def test_version_tracks_weights_tokenizer_and_scoring_code(tmp_path):
    weights = tmp_path / "model"
    weights.mkdir()
    (weights / "head.pt").write_bytes(b"weights")
    tokenizer = weights / "tokenizer.json"
    tokenizer.write_bytes(b"tokenizer-v1")
    code = tmp_path / "classify.py"
    code.write_bytes(b"scoring-v1")
    first = model_version(weights, [code])
    assert model_version(weights, [code]) == first
    (weights / "head.pt").write_bytes(b"new-weights")
    second = model_version(weights, [code])
    assert second != first
    tokenizer.write_bytes(b"tokenizer-v2")
    third = model_version(weights, [code])
    assert third != second
    code.write_bytes(b"scoring-v2")
    assert model_version(weights, [code]) != third


if __name__ == "__main__":
    unittest.main()
