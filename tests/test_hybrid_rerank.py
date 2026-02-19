import unittest
from unittest.mock import patch
from types import SimpleNamespace

from app.rag import _hybrid_rerank


class HybridRerankTests(unittest.TestCase):
    def test_bm25_signal_can_promote_result(self):
        query = "weather volatility anomaly"
        weak_lexical = SimpleNamespace(
            score=0.9,
            node=SimpleNamespace(text="budget planning and finance report"),
        )
        strong_lexical = SimpleNamespace(
            score=0.4,
            node=SimpleNamespace(text="weather volatility anomaly trend analysis"),
        )

        with patch.dict("os.environ", {"VECTOR_WEIGHT": "0.2", "RRF_K": "40"}, clear=False):
            ranked = _hybrid_rerank(query, [weak_lexical, strong_lexical], top_k=1)
        self.assertEqual(ranked[0].node.text, strong_lexical.node.text)


if __name__ == "__main__":
    unittest.main()
