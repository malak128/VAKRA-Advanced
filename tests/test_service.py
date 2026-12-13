import importlib
import os
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(__file__))
from test_embeddings import FakeModel  # noqa: E402

try:
    from fastapi.testclient import TestClient
except ImportError:  # deploy deps not installed
    TestClient = None


class SlowModel(FakeModel):
    def encode(self, texts, **kw):
        if isinstance(texts, str):  # queries only; tool encoding stays fast
            time.sleep(0.5)
        return super().encode(texts, **kw)


@unittest.skipIf(TestClient is None, "fastapi not installed")
class TestService(unittest.TestCase):
    def make_client(self, model_cls=FakeModel, **env):
        self._tmp = tempfile.TemporaryDirectory()
        os.environ.update({
            "MODEL_PATH": "fake-test-model", "EAGER_LOAD": "0", "MODEL_ENABLED": "1",
            "ADMIN_TOKEN": "secret", "API_KEYS": "", "MODEL_TIMEOUT_MS": "1500",
            **env,
        })
        import src.shortlisters.embeddings as emb
        emb._get_model = lambda *a, **k: model_cls()
        import deploy.app.service as service
        service = importlib.reload(service)
        client = TestClient(service.app)
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        self.addCleanup(self._tmp.cleanup)
        pair = sorted(service.ENGINE.pair_tools)[0]
        self.body = {"query": "how many households in the county", "capability": pair[0],
                     "domain": pair[1], "top_k": 5}
        return client, service

    def test_model_then_cache(self):
        c, _ = self.make_client()
        r1 = c.post("/v1/shortlist", json=self.body).json()
        r2 = c.post("/v1/shortlist", json=self.body).json()
        self.assertEqual(r1["source"], "model")
        self.assertEqual(r2["source"], "cache")
        self.assertEqual(len(r1["tools"]), 5)
        self.assertEqual(r1["tools"], r2["tools"])

    def test_admin_switch_triggers_fallback(self):
        c, _ = self.make_client()
        self.assertEqual(c.post("/admin/model/off").status_code, 403)
        self.assertEqual(c.post("/admin/model/off", headers={"X-Admin-Token": "secret"}).status_code, 200)
        r = c.post("/v1/shortlist", json=self.body).json()
        self.assertEqual(r["source"], "fallback")
        self.assertEqual(len(r["tools"]), 5)
        self.assertEqual(c.get("/readyz").status_code, 200)  # still ready: fallback serves

    def test_slow_model_times_out_to_fallback(self):
        c, _ = self.make_client(model_cls=SlowModel, MODEL_TIMEOUT_MS="100")
        r = c.post("/v1/shortlist", json=self.body).json()
        self.assertEqual(r["source"], "fallback")

    def test_validation_and_auth(self):
        c, _ = self.make_client(API_KEYS="k1")
        self.assertEqual(c.post("/v1/shortlist", json=self.body).status_code, 401)
        ok = c.post("/v1/shortlist", json=self.body, headers={"X-API-Key": "k1"})
        self.assertEqual(ok.status_code, 200)
        bad = dict(self.body, domain="no_such_domain")
        self.assertEqual(c.post("/v1/shortlist", json=bad, headers={"X-API-Key": "k1"}).status_code, 404)
        self.assertIn("shortlist_requests_total", c.get("/metrics").text)


if __name__ == "__main__":
    unittest.main()
