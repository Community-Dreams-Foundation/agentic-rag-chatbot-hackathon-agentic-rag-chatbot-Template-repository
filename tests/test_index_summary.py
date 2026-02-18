import unittest

from app.rag import _summarize_sources


class IndexSummaryTests(unittest.TestCase):
    def test_summarize_sources_counts_by_file(self):
        metadatas = [
            {"file_name": "a.txt"},
            {"file_name": "a.txt"},
            {"file_name": "b.pdf"},
            {},
        ]
        rows = _summarize_sources(metadatas)
        self.assertEqual(rows[0]["source"], "a.txt")
        self.assertEqual(rows[0]["chunks"], 2)
        self.assertEqual(rows[1]["source"], "b.pdf")
        self.assertEqual(rows[1]["chunks"], 1)


if __name__ == "__main__":
    unittest.main()

