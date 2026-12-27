import unittest
from unittest.mock import patch

from rag_refill.demo import demo


class DemoTests(unittest.TestCase):
    def test_isolated_refresh_and_restart(self):
        expected = {
            "initial": {"generation": 1, "passages": 5, "embedded": 4, "shared_sources": 2},
            "update": {
                "generation": 2,
                "embedded": 1,
                "reused": 2,
                "pruned": 2,
                "renamed_to": "shipping.md",
            },
            "interrupted": {
                "generation": 2,
                "checkpointed": 1,
                "remaining": 1,
                "answer": "Returns are accepted for 30 days.",
            },
            "retry": {
                "generation": 3,
                "embedded": 1,
                "answer": "Returns are accepted for 60 days.",
            },
        }
        self.assertEqual(demo(), expected)
        self.assertEqual(demo(), expected)

    def test_missing_citations_are_not_reported_as_success(self):
        with patch("rag_refill.demo.Index.search", return_value=[]):
            with self.assertRaisesRegex(RuntimeError, "repeated paragraph"):
                demo()
