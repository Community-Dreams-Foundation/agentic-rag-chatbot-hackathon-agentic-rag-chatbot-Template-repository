import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.rag import _load_documents


class PdfIngestionDispatchTests(unittest.TestCase):
    def test_pdf_file_uses_pdf_loader(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "doc.pdf"
            pdf_path.write_text("fake", encoding="utf-8")

            with patch("app.rag._load_pdf_documents", return_value=["pdf_doc"]) as pdf_mock:
                with patch("app.rag._load_non_pdf_documents", return_value=["txt_doc"]) as txt_mock:
                    docs = _load_documents(pdf_path)

            self.assertEqual(docs, ["pdf_doc"])
            pdf_mock.assert_called_once()
            txt_mock.assert_not_called()

    def test_directory_splits_pdf_and_non_pdf(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "a.pdf").write_text("fake", encoding="utf-8")
            (base / "b.txt").write_text("hello", encoding="utf-8")

            with patch("app.rag._load_pdf_documents", return_value=["pdf_doc"]) as pdf_mock:
                with patch("app.rag._load_non_pdf_documents", return_value=["txt_doc"]) as txt_mock:
                    docs = _load_documents(base)

            self.assertEqual(docs, ["pdf_doc", "txt_doc"])
            pdf_mock.assert_called_once()
            txt_mock.assert_called_once()

    def test_directory_ignores_markdown_and_other_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "a.pdf").write_text("fake", encoding="utf-8")
            (base / "b.txt").write_text("hello", encoding="utf-8")
            (base / "README.md").write_text("should be ignored", encoding="utf-8")
            (base / "notes.csv").write_text("should be ignored", encoding="utf-8")

            with patch("app.rag._load_pdf_documents", return_value=["pdf_doc"]) as pdf_mock:
                with patch("app.rag._load_non_pdf_documents", return_value=["txt_doc"]) as txt_mock:
                    docs = _load_documents(base)

            self.assertEqual(docs, ["pdf_doc", "txt_doc"])
            pdf_mock.assert_called_once()
            txt_mock.assert_called_once()


if __name__ == "__main__":
    unittest.main()
