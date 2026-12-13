import tempfile
import unittest
from pathlib import Path

import pymupdf

from scripts.pdf_highlighter import (
    render_highlighted_pages_html,
)


class TestPDFRendering(unittest.TestCase):

    def test_empty_input(self):
        self.assertEqual(
            render_highlighted_pages_html([]), ""
        )

    def test_safe_filename_rendering(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.pdf"

            with pymupdf.open() as document:
                document.new_page()
                document.save(str(path))

            result = render_highlighted_pages_html(
                [(str(path), "GDPR & AI.pdf", 0)],
                dpi=72,
            )

            self.assertIn("GDPR &amp; AI.pdf", result)
            self.assertIn("data:image/png;base64,", result)


if __name__ == "__main__":
    unittest.main()