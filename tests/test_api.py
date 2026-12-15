import json
import threading
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer

from modeling.engine import analyze
from modeling.spec import DEFAULT_MODEL, DEFAULT_RUN
from serve import Handler


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def request(self, path, data=None):
        client = HTTPConnection(*self.server.server_address, timeout=5)
        try:
            if data is None:
                client.request("GET", path)
            else:
                client.request("POST", path, json.dumps(data), {"Content-Type": "application/json"})
            response = client.getresponse()
            return response.status, response.read()
        finally:
            client.close()

    def test_dashboard_and_cli_share_engine(self):
        status, body = self.request("/api/defaults")
        self.assertEqual(status, 200)
        defaults = json.loads(body)
        status, body = self.request("/api/analyze", defaults)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), analyze(DEFAULT_MODEL, DEFAULT_RUN))

    def test_unsupported_config(self):
        status, body = self.request("/api/analyze", {"model": {}, "run": DEFAULT_RUN})
        self.assertEqual(status, 400)
        self.assertIn("qwen3_moe", json.loads(body)["error"])

    def test_assets(self):
        for path in ("/", "/style.css", "/app.js"):
            self.assertEqual(self.request(path)[0], 200)
        self.assertEqual(self.request("/serve.py")[0], 404)
