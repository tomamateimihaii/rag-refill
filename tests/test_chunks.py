import os
import stat
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rag_refill.chunks import Passage, read_tree


class ReadTreeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_selects_visible_documents_in_posix_path_order(self):
        for name in [
            "z.Txt",
            "x/guide.MARKDOWN",
            "x.md",
            ".skip.txt",
            ".git/notes.txt",
            "x/.cache/skipped.md",
            "x/data.json",
            "x/README",
        ]:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("body", encoding="utf-8")
        self.assertEqual(
            [p.path for p in read_tree(self.root)], ["x.md", "x/guide.MARKDOWN", "z.Txt"]
        )

    def test_offsets_in_normalized_unicode_document(self):
        raw = "  caf\u00e9 \U0001f34e\r\nline  \r\n \t\r\n  second  \r\rthird  \n"
        (self.root / "doc.md").write_bytes(raw.encode("utf-8-sig"))
        text = raw.replace("\r\n", "\n").replace("\r", "\n")
        chunks = read_tree(self.root)
        self.assertEqual(
            [p.text for p in chunks], ["caf\u00e9 \U0001f34e\nline", "second", "third"]
        )
        for chunk in chunks:
            self.assertEqual(chunk.text, text[chunk.start : chunk.end])
        self.assertEqual(chunks[0].start, 2)

    def test_breaks_at_lines_then_words_then_hard_limit(self):
        (self.root / "doc.md").write_bytes(b"one\ntwo three\n\nabcdefghij\n\nother")
        self.assertEqual(
            [p.text for p in read_tree(self.root, 7)],
            ["one", "two", "three", "abcdefg", "hij", "other"],
        )

    def test_no_lost_or_duplicated_characters_for_small_limits(self):
        text = "\t a b   cdefg \n\n aa\u2003bb\nx\n   \t\n\U0001f984zzzz \t"
        (self.root / "data.txt").write_bytes(text.encode())
        expected = [i for i, char in enumerate(text) if not char.isspace()]
        for size in range(1, len(text) + 2):
            with self.subTest(size=size):
                seen = []
                for p in read_tree(self.root, size):
                    self.assertTrue(0 < len(p.text) <= size)
                    self.assertEqual(p.text.strip(), p.text)
                    self.assertEqual(text[p.start : p.end], p.text)
                    seen.extend(i for i in range(p.start, p.end) if not text[i].isspace())
                self.assertEqual(seen, expected)

    def test_new_paragraph_moves_offsets_without_changing_later_text(self):
        path = self.root / "doc.md"
        path.write_bytes(b"first\n\nsecond\n\nsecond")
        before = read_tree(self.root)
        self.assertEqual(before[-1], Passage("doc.md", 15, 21, "second"))
        path.write_bytes(b"first\n\nnew\n\nsecond\n\nsecond")
        after = read_tree(self.root)
        self.assertEqual(
            after[2:], tuple(Passage(p.path, p.start + 5, p.end + 5, p.text) for p in before[1:])
        )

    def test_empty_tree_and_blank_text(self):
        self.assertEqual(read_tree(self.root), ())
        (self.root / "empty.txt").write_bytes(b"\t\n \r\n")
        self.assertEqual(read_tree(self.root), ())

    def test_invalid_limit_rejected_even_for_empty_tree(self):
        for value in (0, -1, 2.5, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                read_tree(self.root, value)

    def test_missing_non_directory_unreadable_or_invalid_sources_fail(self):
        path = self.root / "bad.md"
        with self.assertRaises(FileNotFoundError):
            read_tree(path)
        path.write_bytes(b"\x80")
        with self.assertRaises(NotADirectoryError):
            read_tree(path)
        with self.assertRaisesRegex(ValueError, "bad.md"):
            read_tree(self.root)
        with (
            patch.object(Path, "read_text", side_effect=PermissionError),
            self.assertRaises(PermissionError),
        ):
            read_tree(self.root)
        with (
            patch.object(Path, "iterdir", side_effect=PermissionError),
            self.assertRaises(PermissionError),
        ):
            read_tree(self.root)

    def test_symlinks_are_excluded_even_for_directories(self):
        doc = self.root / "real.txt"
        doc.write_bytes(b"hello")
        try:
            (self.root / "alias.txt").symlink_to(doc)
            (self.root / "loop").symlink_to(self.root, target_is_directory=True)
        except (OSError, NotImplementedError) as error:
            self.skipTest(f"Creating symlinks requires platform support and permissions: {error}")
        self.assertEqual(read_tree(self.root), (Passage("real.txt", 0, 5, "hello"),))

    @unittest.skipUnless(os.name == "nt", "Windows-specific filesystem flags")
    def test_junctions_and_hidden_attributes_are_excluded(self):
        (self.root / "joined").mkdir()
        (self.root / "joined/child.md").write_bytes(b"skip")
        (self.root / "hidden.txt").write_bytes(b"skip")
        lstat = Path.lstat

        def attributes(path):
            if path.name == "joined":
                return SimpleNamespace(
                    st_mode=stat.S_IFDIR, st_reparse_tag=stat.IO_REPARSE_TAG_MOUNT_POINT
                )
            if path.name == "hidden.txt":
                return SimpleNamespace(
                    st_mode=stat.S_IFREG,
                    st_reparse_tag=0,
                    st_file_attributes=stat.FILE_ATTRIBUTE_HIDDEN,
                )
            return lstat(path)

        with patch.object(Path, "lstat", attributes):
            self.assertEqual(read_tree(self.root), ())
