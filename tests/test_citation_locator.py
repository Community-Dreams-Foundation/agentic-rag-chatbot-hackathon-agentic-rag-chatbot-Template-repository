import unittest

from app.rag import _build_locator


class CitationLocatorTests(unittest.TestCase):
    def test_locator_includes_page_and_section_when_available(self):
        locator = _build_locator(
            {
                "chunk_id": "paper-1-4",
                "page_label": 7,
                "section": "Limitations",
            }
        )
        self.assertEqual(locator, "paper-1-4; page=7; section=Limitations")

    def test_locator_defaults_to_chunk_only(self):
        locator = _build_locator({"chunk_id": "chunk-9"})
        self.assertEqual(locator, "chunk-9")


if __name__ == "__main__":
    unittest.main()

