import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.rag import ask


class _FakeRetriever:
    def __init__(self, items):
        self._items = items

    def retrieve(self, _question):
        return self._items


class _FakeIndex:
    def __init__(self, items):
        self._items = items

    def as_retriever(self, similarity_top_k=3):
        return _FakeRetriever(self._items)


class RagGuardTests(unittest.TestCase):
    def test_no_retrieval_refuses(self):
        with patch("app.rag._load_index", return_value=_FakeIndex([])):
            result = ask("What is the CEO's phone number?")

        self.assertEqual(result.answer_mode, "no_retrieval")
        self.assertEqual(result.citations, [])
        self.assertIn("could not find", result.answer.lower())

    def test_low_confidence_refuses(self):
        low_score_item = SimpleNamespace(
            score=0.01,
            node=SimpleNamespace(
                text="Irrelevant chunk.",
                metadata={"file_name": "tiny_doc.txt", "chunk_id": "tiny-1"},
            ),
        )
        with patch("app.rag._load_index", return_value=_FakeIndex([low_score_item])):
            with patch.dict(os.environ, {"RETRIEVAL_MIN_SCORE": "0.2"}, clear=False):
                result = ask("Unrelated question")

        self.assertEqual(result.answer_mode, "low_confidence")
        self.assertEqual(result.citations, [])
        self.assertIn("could not find", result.answer.lower())

    def test_ungrounded_llm_output_is_rejected(self):
        strong_item = SimpleNamespace(
            score=0.95,
            node=SimpleNamespace(
                text="Apple provides an integrated ecosystem of devices and services.",
                metadata={"file_name": "apple.txt", "chunk_id": "apple-1"},
            ),
        )
        with patch("app.rag._load_index", return_value=_FakeIndex([strong_item])):
            with patch(
                "app.rag._synthesize_with_llm",
                return_value=(
                    "Based on general knowledge, Apple also provides many services.",
                    "ollama",
                ),
            ):
                result = ask("What services does Apple provide?")

        self.assertEqual(result.answer_mode, "ungrounded_rejected")
        self.assertEqual(result.citations, [])
        self.assertIn("could not find", result.answer.lower())

    def test_llm_output_with_invalid_citation_tag_is_rejected(self):
        strong_item = SimpleNamespace(
            score=0.95,
            node=SimpleNamespace(
                text="Apple provides an integrated ecosystem of devices and services.",
                metadata={"file_name": "apple.txt", "chunk_id": "apple-1"},
            ),
        )
        with patch("app.rag._load_index", return_value=_FakeIndex([strong_item])):
            with patch(
                "app.rag._synthesize_with_llm",
                return_value=("Apple provides services [C9].", "ollama"),
            ):
                result = ask("What services does Apple provide?")

        self.assertEqual(result.answer_mode, "citation_misaligned")
        self.assertEqual(result.citations, [])
        self.assertIn("could not find", result.answer.lower())

    def test_fallback_answer_contains_citation_tags(self):
        strong_item = SimpleNamespace(
            score=0.95,
            node=SimpleNamespace(
                text="Apple provides an integrated ecosystem of devices and services.",
                metadata={"file_name": "apple.txt", "chunk_id": "apple-1"},
            ),
        )
        with patch("app.rag._load_index", return_value=_FakeIndex([strong_item])):
            with patch("app.rag._synthesize_with_llm", return_value=None):
                result = ask("What services does Apple provide?")

        self.assertEqual(result.answer_mode, "retrieved_fallback")
        self.assertIn("[C1]", result.answer)

    def test_only_used_citations_are_returned_and_reindexed(self):
        item1 = SimpleNamespace(
            score=0.95,
            node=SimpleNamespace(
                text="First chunk text.",
                metadata={"file_name": "a.txt", "chunk_id": "a-1"},
            ),
        )
        item2 = SimpleNamespace(
            score=0.90,
            node=SimpleNamespace(
                text="Second chunk text.",
                metadata={"file_name": "b.txt", "chunk_id": "b-1"},
            ),
        )
        with patch("app.rag._load_index", return_value=_FakeIndex([item1, item2])):
            with patch(
                "app.rag._synthesize_with_llm",
                return_value=("Answer uses only second source [C2].", "ollama"),
            ):
                result = ask("Question?")

        self.assertEqual(result.answer_mode, "ollama")
        self.assertIn("[C1]", result.answer)
        self.assertNotIn("[C2]", result.answer)
        self.assertEqual(len(result.citations), 1)
        self.assertEqual(result.citations[0].source, "b.txt")


if __name__ == "__main__":
    unittest.main()
