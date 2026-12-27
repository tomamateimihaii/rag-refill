import io
import json
import unittest
from http.client import BadStatusLine, HTTPResponse
from unittest.mock import Mock, patch

from rag_refill.encoders import Lexical, Ollama


class LexicalTests(unittest.TestCase):
    def test_unicode_counts_are_stable_across_document_and_query(self):
        encoder = Lexical()
        first, second = encoder.embed(["Straße, STRASSE!", "cafe\u0301"])
        self.assertEqual(len(first), 256)
        # A persisted v1 index must keep the same bins after a process restart.
        self.assertEqual(first[25], 2.0)
        self.assertEqual(sum(first), 2)
        self.assertEqual(first, [2 * value for value in Lexical().query("strasse")])
        self.assertEqual(second, Lexical().query("CAFÉ"))
        self.assertNotEqual(second, Lexical().query("street"))

    def test_symbol_only_text_produces_a_vector(self):
        self.assertEqual(sum(Lexical().query("🗺️ 🕵️")), 2.0)

    def test_blank_text(self):
        self.assertEqual(Lexical().embed([]), [])
        with self.assertRaises(ValueError):
            Lexical().query(" \t")


class OllamaTests(unittest.TestCase):
    def setUp(self):
        self.encoder = Ollama("embeddinggemma")
        self.connect = self.enterContext(patch("rag_refill.encoders.HTTPConnection"))
        self.connection = self.connect.return_value

    def reply(self, body: bytes, status: int = 200, length: int | None = None) -> None:
        # Exercise the actual stdlib HTTP decoder, backed solely by in-memory bytes.
        size = len(body) if length is None else length
        headers = f"HTTP/1.1 {status} Status\r\nContent-Length: {size}\r\n\r\n".encode()
        sock = Mock()
        sock.makefile.return_value = io.BytesIO(headers + body)
        response = HTTPResponse(sock)
        response.begin()
        self.connection.getresponse.return_value = response

    def test_model_scopes_cache(self):
        self.assertEqual(self.encoder.space, Ollama("embeddinggemma").space)
        self.assertNotEqual(self.encoder.space, Ollama("embeddinggemma:v2").space)
        self.assertNotEqual(self.encoder.space, Lexical.space)
        for name in ("", " ", "two names", "leading\n"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                Ollama(name)

    def test_no_request_for_empty_or_invalid_batch(self):
        self.assertEqual(self.encoder.embed([]), [])
        with self.assertRaises(ValueError):
            self.encoder.embed(["ready", " \t"])
        self.connect.assert_not_called()

    def test_loopback_batch_preserves_order_and_disables_truncation(self):
        self.reply(b'{"embeddings":[[0.5,-0.5],[1.0,0.0]]}')
        texts = ["first", "café"]
        self.assertEqual(self.encoder.embed(texts), [[0.5, -0.5], [1.0, 0.0]])
        self.connect.assert_called_once_with("127.0.0.1", 11434, timeout=60)
        method, path, body, headers = self.connection.request.call_args.args
        self.assertEqual((method, path), ("POST", "/api/embed"))
        self.assertEqual(headers["Content-Type"], "application/json")
        self.assertEqual(
            json.loads(body), {"model": "embeddinggemma", "input": texts, "truncate": False}
        )
        self.connection.close.assert_called_once()

    def test_query_is_a_singleton_batch(self):
        self.reply(b'{"embeddings":[[1.0]]}')
        self.assertEqual(self.encoder.query("test"), [1.0])
        self.assertEqual(json.loads(self.connection.request.call_args.args[2])["input"], ["test"])

    def test_http_errors_and_redirects_do_not_echo_response(self):
        for status in (307, 400, 503):
            with self.subTest(status=status):
                self.connection.reset_mock()
                self.reply(b"private", status=status)
                with self.assertRaisesRegex(RuntimeError, str(status)) as error:
                    self.encoder.query("private")
                self.assertNotIn("private", str(error.exception))
                self.connection.request.assert_called_once()
                self.connection.close.assert_called_once()

    def test_transport_failure_closes_without_echoing_input(self):
        for cause in (TimeoutError("private"), BadStatusLine("private")):
            with self.subTest(cause=cause):
                self.connection.reset_mock()
                self.connection.getresponse.side_effect = cause
                with self.assertRaises(RuntimeError) as error:
                    self.encoder.query("private")
                self.assertNotIn("private", str(error.exception))
                self.connection.close.assert_called_once()

    def test_missing_or_malformed_embeddings(self):
        for body in (
            b"private",
            b"\xff",
            b"[]",
            b'{"error":"private"}',
            b'{"embeddings":[]}',
            b'{"embeddings":[1]}',
            b'{"embeddings":[[1],[2]]}',
        ):
            with self.subTest(body=body):
                self.reply(body)
                with self.assertRaises(RuntimeError) as error:
                    self.encoder.query("private")
                self.assertNotIn("private", str(error.exception))

    def test_truncated_body_rejected_even_when_json_is_valid(self):
        self.reply(b'{"embeddings":[[1]]}', length=999)
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            self.encoder.query("test")

    def test_oversized_response_rejected_before_decode(self):
        self.reply(b'{"embeddings":[[1]]}')
        with (
            patch("rag_refill.encoders._MAX_BYTES", 8),
            self.assertRaisesRegex(RuntimeError, "exceeds"),
        ):
            self.encoder.query("test")
