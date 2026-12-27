from __future__ import annotations

import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

from rag_refill import Conflict, Index, Lexical, Source


class RefreshTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temp) / "notes"
        self.root.mkdir()
        self.doc = self.root / "manual.md"
        self.db = Path(temp) / "café #3 %.sqlite3"
        self.encoder = Lexical()
        self.index = Index(self.db, self.encoder)
        self.write("original")

    def write(self, text):
        self.doc.write_text(text, encoding="utf-8")

    def results(self):
        return [hit.text for hit in Index(self.db).search("original", limit=1000)]

    def test_plan_and_missing_search_do_not_create_database(self):
        with patch.object(self.encoder, "embed") as encode:
            plan = self.index.plan(self.root)
            self.assertEqual((plan.generation, plan.to_embed, plan.added), (0, 1, ("manual.md",)))
            with self.assertRaisesRegex(ValueError, "sync first"):
                self.index.search("foo")
            encode.assert_not_called()
        self.assertFalse(self.db.exists())

    def test_duplicates_keep_all_sources_and_unchanged_run_costs_nothing(self):
        self.write("first\n\nsame\n\nsame")
        (self.root / "a.txt").write_bytes(b"same")
        with patch.object(self.encoder, "embed", wraps=self.encoder.embed) as embed:
            made = self.index.sync(self.root)
            again = self.index.sync(self.root)
            embed.assert_called_once_with(["same", "first"])
        self.assertEqual((made.embedded, made.plan.passages), (2, 4))
        self.assertEqual((again.generation, again.batches, again.plan.needs_sync), (1, 0, False))
        top = self.index.search("same", limit=1)[0]
        self.assertEqual(top.text, "same")
        self.assertAlmostEqual(top.score, 1.0)
        self.assertEqual(
            top.sources,
            (Source("a.txt", 0, 4), Source("manual.md", 7, 11), Source("manual.md", 13, 17)),
        )

    def test_moving_text_and_normalizing_newlines_refreshes_offsets_only(self):
        self.write("alpha\n\nbeta")
        self.index.sync(self.root)
        self.doc.write_bytes(b" beta\r\n\r\nalpha")
        update = self.index.sync(self.root)
        self.assertEqual(update.plan.modified, ("manual.md",))
        self.assertEqual((update.generation, update.embedded), (2, 0))
        self.assertEqual(self.index.search("beta")[0].sources, (Source("manual.md", 1, 5),))
        self.write(" beta\n\nalpha")
        self.assertFalse(self.index.plan(self.root).needs_sync)

    def test_shorter_limit_and_nondivisible_batch(self):
        self.write("abcdefghij")
        made = self.index.sync(self.root, max_chars=4, batch_size=2)
        self.assertEqual((made.batches, made.embedded), (2, 3))
        self.assertCountEqual(self.results(), ["abcd", "efgh", "ij"])
        self.assertEqual(self.index.sync(self.root).plan.to_prune, 3)

    def test_protect_empty_source_and_wrong_folder(self):
        self.index.sync(self.root)
        self.doc.unlink()
        with self.assertRaisesRegex(ValueError, "allow-empty"):
            self.index.sync(self.root)
        with self.assertRaisesRegex(ValueError, "another source"):
            self.index.sync(self.root.parent, allow_empty=True)
        self.assertEqual(self.results(), ["original"])
        self.assertEqual(self.index.sync(self.root, allow_empty=True).plan.to_prune, 1)
        with patch.object(self.encoder, "query") as query:
            self.assertEqual(self.index.search("test"), [])
            query.assert_not_called()
        self.assertFalse(self.index.plan(self.root).needs_sync)

    def test_invalid_source_aborts_before_any_embedding(self):
        self.index.sync(self.root)
        self.write("edited")
        (self.root / "bad.md").write_bytes(b"\xff")
        with patch.object(self.encoder, "embed") as embed, self.assertRaises(ValueError):
            self.index.sync(self.root)
        embed.assert_not_called()
        self.assertEqual(self.results(), ["original"])

    def test_validation_and_other_databases(self):
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("CREATE TABLE unrelated(a INTEGER)")
        original = self.db.read_bytes()
        with self.assertRaisesRegex(ValueError, "Unrecognized"):
            self.index.sync(self.root)
        self.assertEqual(self.db.read_bytes(), original)
        with self.assertRaises(ValueError):
            Index(self.doc)
        with self.assertRaises(ValueError):
            self.index.sync(self.root, batch_size=0)
        with self.assertRaises(ValueError):
            self.index.search("a", limit=0)
        with self.assertRaises(ValueError):
            self.index.search("\t")

    def test_encoder_switch_is_explicit_and_never_mixes_vectors(self):
        self.index.sync(self.root)
        model = Mock(space="tiny:v2")
        model.embed.return_value = [[2.0, -3.0]]
        model.query.return_value = [-2.0, 3.0]
        other = Index(self.db, model)
        self.assertTrue(other.plan(self.root).space_changed)
        with self.assertRaisesRegex(ValueError, "replace-encoder"):
            other.sync(self.root)
        model.embed.assert_not_called()
        with self.assertRaisesRegex(ValueError, "active encoder"):
            other.search("test")
        model.query.assert_not_called()
        switched = other.sync(self.root, replace_encoder=True)
        self.assertEqual((switched.embedded, switched.plan.to_prune), (1, 1))
        self.assertAlmostEqual(other.search("test")[0].score, -1.0)
        self.assertEqual(self.index.plan(self.root).to_embed, 1)
        model.query.return_value = [1]
        with self.assertRaisesRegex(ValueError, "dimensions"):
            other.search("test")

    def test_invalid_batches_never_publish_or_checkpoint_any_part(self):
        self.index.sync(self.root)
        self.write("replacement\n\nanother")
        for bad in (
            [],
            [0],
            [1],
            [True],
            ["1"],
            [float("inf")],
            [float("nan")],
            [10**400],
            [0.0] * 256,
            [True] * 256,
            [float("nan")] * 256,
        ):
            with (
                self.subTest(length=len(bad)),
                patch.object(self.encoder, "embed", return_value=[[1.0] * 256, bad]),
                self.assertRaises(ValueError),
            ):
                self.index.sync(self.root)
        with (
            patch.object(self.encoder, "embed", return_value=[[1.0] * 256]),
            self.assertRaises(ValueError),
        ):
            self.index.sync(self.root)
        self.assertEqual(self.index.plan(self.root).to_embed, 2)
        self.assertEqual(self.results(), ["original"])

    def test_previously_unpublished_checkpoint_survives_restart(self):
        self.write("one\n\ntwo")
        with patch.object(
            self.encoder, "embed", side_effect=[Lexical().embed(["one"]), KeyboardInterrupt()]
        ):
            with self.assertRaises(KeyboardInterrupt):
                self.index.sync(self.root, batch_size=1)
        with self.assertRaisesRegex(ValueError, "sync first"):
            self.index.search("one")
        self.write("one\n\nthree")
        fresh = Index(self.db)
        self.assertEqual(fresh.plan(self.root).to_embed, 1)
        self.assertEqual(fresh.sync(self.root).generation, 1)
        self.assertCountEqual(self.results(), ["one", "three"])

    def test_source_edit_mid_batch_aborts_and_orphan_is_pruned(self):
        self.index.sync(self.root)
        self.write("intermediate")

        def edit(texts):
            self.write("final")
            return Lexical().embed(texts)

        with (
            patch.object(self.encoder, "embed", side_effect=edit),
            self.assertRaisesRegex(Conflict, "Source"),
        ):
            self.index.sync(self.root)
        self.assertEqual(self.results(), ["original"])
        update = self.index.sync(self.root)
        self.assertEqual((update.plan.to_prune, update.embedded), (2, 1))
        self.assertEqual(self.results(), ["final"])

    def test_slow_writer_cannot_clobber_new_generation(self):
        self.index.sync(self.root)
        self.write("second")

        def faster_writer(texts):
            self.assertEqual(self.results(), ["original"])
            self.write("newest")
            Index(self.db).sync(self.root)
            return Lexical().embed(texts)

        with (
            patch.object(self.encoder, "embed", side_effect=faster_writer),
            self.assertRaisesRegex(Conflict, "Another"),
        ):
            self.index.sync(self.root)
        self.assertEqual(self.results(), ["newest"])
        self.assertFalse(self.index.plan(self.root).needs_sync)

    def test_rollback_of_failed_publication_retains_completed_vectors(self):
        self.index.sync(self.root)
        self.write("updated")
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("""CREATE TRIGGER stop_publish BEFORE INSERT ON sources
                          BEGIN SELECT RAISE(ABORT, 'out of space'); END""")
        with self.assertRaisesRegex(sqlite3.IntegrityError, "out of space"):
            self.index.sync(self.root)
        self.assertEqual(self.results(), ["original"])
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("DROP TRIGGER stop_publish")
        retry = self.index.sync(self.root)
        self.assertEqual((retry.generation, retry.embedded), (2, 0))
        self.assertEqual(self.results(), ["updated"])

    def test_empty_file_left_by_first_run_can_be_initialized(self):
        self.db.touch()
        self.assertEqual(self.index.sync(self.root).generation, 1)
        self.assertEqual(self.results(), ["original"])

    def test_process_death_mid_write_allows_search_then_retry(self):
        # Force dirty pages out of SQLite's small cache, then kill just the child.
        self.write("\n\n".join(f"passage {n}" for n in range(120)))
        self.index.sync(self.root)
        before = self.results()
        script = """
import os, sqlite3, sys
db = sqlite3.connect(sys.argv[1])
db.execute('PRAGMA cache_size=2')
db.execute('BEGIN IMMEDIATE')
for table in ('sources', 'texts', 'vectors'):
    db.execute('DELETE FROM ' + table)
os._exit(7)
"""
        child = subprocess.run([sys.executable, "-I", "-c", script, str(self.db)], timeout=30)
        self.assertEqual(child.returncode, 7)
        self.assertTrue(Path(str(self.db) + "-journal").exists())
        self.assertEqual(self.results(), before)
        self.write("after recovery")
        self.assertEqual(self.index.sync(self.root).generation, 2)
        self.assertEqual(self.results(), ["after recovery"])
