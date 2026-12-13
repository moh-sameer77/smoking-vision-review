import io
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient
from PIL import Image

from app import create_app
from review import ReviewQueue, RETENTION
from vision import decode_image, evaluate


class TestDouble:
    digest = "fixture"
    calls = 0

    def score(self, picture):
        self.calls += 1
        assert picture.mode == "RGB"
        return 0.93


def png():
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), "gray").save(buf, format="PNG")
    return buf.getvalue()


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.q = ReviewQueue(Path(self.tmp.name) / "t.sqlite")

    def send(self, n, t, score=0.9, stream="lab"):
        return self.q.record(stream, str(n), score, "fixture", now=t)

    def test_repeated_samples_and_short_spacing_do_not_double_count(self):
        self.assertIsNone(self.send(1, 20)["review_id"])
        self.assertIsNone(self.send(1, 21)["review_id"])
        self.assertEqual(self.send(2, 20.1)["status"], "skipped_interval")
        self.assertIsNone(self.send(3, 21)["review_id"])
        self.assertIsNotNone(self.send(4, 22)["review_id"])

    def test_gap_uncertainty_and_per_stream_isolation(self):
        self.send(1, 20)
        self.send(2, 21)
        self.assertIsNone(self.send(3, 27)["review_id"])
        self.assertEqual(self.send(4, 28, 0.5)["status"], "uncertain")
        self.send(5, 29)
        self.send(6, 30, stream="other")
        self.assertIsNone(self.send(7, 31)["review_id"])
        self.assertIsNotNone(self.send(8, 32)["review_id"])

    def test_cooldown_and_manual_review(self):
        out = [self.send(t, t, 0.05 if t == 23 else 0.9) for t in range(20, 27)]
        ids = [x["review_id"] for x in out if x["review_id"]]
        self.assertEqual(len(ids), 1)
        self.assertEqual(self.q.list(10, now=27)[0]["state"], "pending")
        self.assertEqual(self.q.decide(ids[0], "confirmed", now=27), "updated")
        self.assertEqual(self.q.decide(ids[0], "dismissed", now=28), "already_reviewed")
        self.assertEqual(self.q.list(10, now=28)[0]["state"], "confirmed")
        self.assertEqual(self.q.list(10, now=27 + RETENTION), [])

    def test_parser_rejects_non_image(self):
        with self.assertRaises(ValueError):
            decode_image(b"not an image")
        self.assertEqual(decode_image(png()).size, (16, 16))

    def test_evaluation_counts_each_verdict(self):
        root = Path(self.tmp.name)
        (root / "x.png").write_bytes(png())
        (root / "fixtures.csv").write_text("path,label\nx.png,1\nx.png,0\n")
        report = evaluate(TestDouble(), root / "fixtures.csv", 0.85)
        self.assertEqual((report["tp"], report["fp"], report["fn"], report["tn"]), (1, 1, 0, 0))
        self.assertEqual(report["precision"], 0.5)

    def test_api_auth_formats_and_idempotency(self):
        key = "test-only-random-local-key-value"
        model = TestDouble()
        with TestClient(create_app(model, self.q, key)) as client:
            self.assertEqual(client.get("/health").json()["status"], "ready")
            self.assertEqual(client.get("/v1/reviews").status_code, 401)
            headers = {"X-API-Key": key, "X-Stream": "demo",
                       "X-Frame-Id": str(uuid4()), "Content-Type": "image/png"}
            bad_format = client.post("/v1/frames", content=png(),
                                     headers={**headers, "Content-Type": "text/plain"})
            self.assertEqual(bad_format.status_code, 415)
            self.assertEqual(client.post("/v1/frames", content=b"bad", headers=headers).status_code, 422)
            first = client.post("/v1/frames", content=png(), headers=headers)
            retry = client.post("/v1/frames", content=png(), headers=headers)
            self.assertEqual(first.status_code, 200)
            self.assertEqual(first.json(), retry.json())
            self.assertEqual(model.calls, 1)
            self.assertEqual(client.get("/v1/reviews", headers={"X-API-Key": key}).json()["items"], [])


if __name__ == "__main__":
    unittest.main()
