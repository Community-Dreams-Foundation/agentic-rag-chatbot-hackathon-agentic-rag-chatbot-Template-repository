import unittest
from types import SimpleNamespace

from app.rag import _filter_already_indexed_documents


class IngestionDedupeTests(unittest.TestCase):
    def test_skips_docs_with_same_name_and_size(self):
        docs = [
            SimpleNamespace(metadata={"file_name": "a.txt", "file_size_bytes": 100}),
            SimpleNamespace(metadata={"file_name": "b.txt", "file_size_bytes": 200}),
        ]
        existing = {("a.txt", 100)}
        filtered = _filter_already_indexed_documents(docs, existing)
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0].metadata["file_name"], "b.txt")

    def test_keeps_doc_when_size_differs(self):
        docs = [SimpleNamespace(metadata={"file_name": "a.txt", "file_size_bytes": 101})]
        existing = {("a.txt", 100)}
        filtered = _filter_already_indexed_documents(docs, existing)
        self.assertEqual(len(filtered), 1)


if __name__ == "__main__":
    unittest.main()

