"""Source-document links must work without local research artifacts."""
import tempfile
import unittest
from pathlib import Path

from check_project_layout import check_document_links


class DocumentationLinks(unittest.TestCase):
    def test_clean_checkout_does_not_require_generated_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "docs").mkdir()
            (root / "docs/artifacts.md").write_text("Index", encoding="utf-8")
            page = root / "README.md"
            page.write_text("[Index](docs/artifacts.md)\n[Saved output](artifacts/result.md)\n[Run](runs/e024/config.json)", encoding="utf-8")
            self.assertEqual(check_document_links([page], root), [])

    def test_missing_source_link_is_still_an_error(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            page = root / "README.md"
            page.write_text("[Guide](docs/missing.md)", encoding="utf-8")
            self.assertEqual(check_document_links([page], root), [(str(page), "docs/missing.md")])

    def test_encoded_spaces_and_code_like_brackets(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "paper notes.md").write_text("Paper", encoding="utf-8")
            page = root / "README.md"
            page.write_text("[Paper](paper%20notes.md)\nscope['factory'](checkpoint['config'])\n[Web](https://example.com)", encoding="utf-8")
            self.assertEqual(check_document_links([page], root), [])


if __name__ == "__main__":
    unittest.main()
