"""CLI workflows against a disposable corpus and SQLite index."""

import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rag_refill import cli


class CliTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(TemporaryDirectory()))
        self.docs = self.base / "help center"
        self.docs.mkdir()
        self.guide = self.docs / "guide.md"
        self.guide.write_text("Welcome\n\nReturns accepted.", encoding="utf-8")
        self.db = self.base / "local cache.sqlite3"

    def invoke(self, *args, status=0):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli.main([*args, "--db", str(self.db)])
        self.assertEqual(code, status, (out.getvalue(), err.getvalue()))
        if status == 2:
            self.assertEqual(out.getvalue(), "")
            self.assertTrue(err.getvalue())
            return err.getvalue()
        self.assertEqual(err.getvalue(), "")
        return out.getvalue()

    def module(self, *args, status=0):
        # Resolve the current package before changing cwd, including for a src checkout.
        result = subprocess.run(
            [sys.executable, "-m", "rag_refill", *args, "--json"],
            cwd=self.base,
            env={**os.environ, "PYTHONPATH": str(Path(cli.__file__).resolve().parents[1])},
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, status, result.stderr)
        self.assertEqual(result.stderr, "")
        return json.loads(result.stdout)

    def test_module_commands_share_persisted_default_database(self):
        (self.docs / "faq.txt").write_text("Returns accepted.", encoding="utf-8")
        pending = self.module("plan", self.docs.name, "--check", status=1)
        self.assertEqual(pending["to_embed"], 2)
        self.assertFalse((self.base / "rag-refill.sqlite3").exists())
        result = self.module("sync", self.docs.name, "--batch-size", "1")
        self.assertEqual(result["batches"], 2)
        self.assertEqual(result["plan"], pending)
        hits = self.module("search", "Returns", "--limit", "1")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["text"], "Returns accepted.")
        self.assertEqual(
            hits[0]["sources"],
            [
                {"path": "faq.txt", "start": 0, "end": 17},
                {"path": "guide.md", "start": 9, "end": 26},
            ],
        )

    def test_demo_json_runs_without_a_persistent_database(self):
        report = self.module("demo")
        self.assertEqual(report["interrupted"]["remaining"], report["retry"]["embedded"])
        self.assertFalse((self.base / "rag-refill.sqlite3").exists())

    def test_check_reports_only_pending_changes(self):
        plan = ("plan", str(self.docs), "--check")
        self.invoke("sync", str(self.docs))
        self.assertIn("Up to date", self.invoke(*plan))
        self.guide.write_text("Welcome", encoding="utf-8")
        changes = json.loads(self.invoke(*plan, "--json", status=1))
        self.assertEqual(changes["modified"], ["guide.md"])
        self.assertEqual(changes["to_embed"], 0)
        self.assertEqual(changes["to_prune"], 1)
        self.assertIn("Returns accepted.", self.invoke("search", "Returns"))
        self.invoke("sync", str(self.docs))
        self.assertNotIn("Returns accepted.", self.invoke("search", "Returns"))
        self.assertFalse(json.loads(self.invoke(*plan, "--json"))["needs_sync"])

    def test_max_chars_applies_to_plan_and_sync(self):
        self.guide.write_text("aa bb cc", encoding="utf-8")
        options = [str(self.docs), "--max-chars", "2", "--json"]
        plan = json.loads(self.invoke("plan", *options))
        self.assertEqual(plan["passages"], 3)
        self.assertEqual(json.loads(self.invoke("sync", *options))["plan"], plan)
        self.assertIn("guide.md [3:5]", self.invoke("search", "bb", "--limit", "1"))

    def test_replacing_with_empty_index_requires_explicit_flag(self):
        self.invoke("sync", str(self.docs))
        self.guide.unlink()
        error = self.invoke("sync", str(self.docs), "--json", status=2)
        self.assertIn("--allow-empty", json.loads(error)["error"])
        self.assertIn("Returns accepted.", self.invoke("search", "Returns"))
        self.invoke("sync", str(self.docs), "--allow-empty")
        self.assertEqual(json.loads(self.invoke("search", "Returns", "--json")), [])

    def test_ollama_plan_and_encoder_guard_are_offline(self):
        self.invoke("sync", str(self.docs))
        options = [str(self.docs), "--ollama", "local-model", "--json"]
        with patch("rag_refill.encoders.HTTPConnection") as connection:
            plan = json.loads(self.invoke("plan", *options))
            self.assertTrue(plan["space_changed"])
            self.assertEqual(plan["to_embed"], 2)
            error = self.invoke("sync", *options, status=2)
            self.assertIn("--replace-encoder", json.loads(error)["error"])
            connection.assert_not_called()

    def test_missing_index_and_invalid_limits_report_errors_on_stderr(self):
        error = self.invoke("search", "Returns", "--json", status=2)
        self.assertIn("sync", json.loads(error)["error"])
        self.assertFalse(self.db.exists())
        for args in (
            ("plan", str(self.docs), "--max-chars", "0"),
            ("sync", str(self.docs), "--batch-size", "-1"),
            ("search", "Returns", "--limit", "0"),
        ):
            with self.subTest(args=args):
                self.assertIn("positive integer", self.invoke(*args, status=2))
