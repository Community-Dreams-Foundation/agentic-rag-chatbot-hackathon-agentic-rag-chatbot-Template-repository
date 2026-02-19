import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.rag import ask


class TelemetryLoggingTests(unittest.TestCase):
    def test_no_retrieval_writes_telemetry_event(self):
        class _FakeRetriever:
            def retrieve(self, _question):
                return []

        class _FakeIndex:
            def as_retriever(self, similarity_top_k=3):
                return _FakeRetriever()

        with tempfile.TemporaryDirectory() as tmpdir:
            telemetry_path = Path(tmpdir) / "qa_telemetry.jsonl"
            with patch("app.rag._load_index", return_value=_FakeIndex()):
                with patch.dict("os.environ", {"TELEMETRY_PATH": str(telemetry_path)}, clear=False):
                    result = ask("unknown question")

            self.assertEqual(result.answer_mode, "no_retrieval")
            self.assertTrue(telemetry_path.exists())
            lines = telemetry_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertGreaterEqual(len(lines), 1)
            event = json.loads(lines[-1])
            self.assertEqual(event["mode"], "no_retrieval")
            self.assertEqual(event["retrieved_candidates"], 0)


if __name__ == "__main__":
    unittest.main()

