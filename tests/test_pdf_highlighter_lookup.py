import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.pdf_highlighter import _find_pdf


class TestPDFLookup(unittest.TestCase):

    def test_valid_pdf(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "GDPR.pdf"
            path.touch()

            with patch(
                "scripts.pdf_highlighter.DATA_DIR", directory
            ):
                self.assertEqual(
                    _find_pdf("gdpr.pdf"),
                    str(path.resolve()),
                )

    def test_invalid_paths(self):
        self.assertIsNone(_find_pdf("../secret.pdf"))
        self.assertIsNone(_find_pdf("document.txt"))
        self.assertIsNone(_find_pdf(""))

    def test_missing_pdf(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch(
                "scripts.pdf_highlighter.DATA_DIR", directory
            ):
                self.assertIsNone(_find_pdf("missing.pdf"))


if __name__ == "__main__":
    unittest.main()