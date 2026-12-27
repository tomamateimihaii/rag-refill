"""A repeatable offline baseline and an optional loopback Ollama client."""

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
from typing import Protocol

_MAX_BYTES = 16 * 1024 * 1024


class Encoder(Protocol):
    """Change space whenever weights, preprocessing, or vector semantics change."""

    @property
    def space(self) -> str: ...

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per passage in input order."""
        ...

    def query(self, text: str) -> list[float]:
        """Encode a search query in the same vector space."""
        ...


def _check(text: str) -> None:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected nonblank text to embed")


class Lexical:
    """Hash casefolded word counts into 256 bins for offline examples."""

    space = "lexical:blake2s-256-bins:v1"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self.query(text) for text in texts]

    def query(self, text: str) -> list[float]:
        _check(text)
        folded = unicodedata.normalize("NFC", text.casefold())
        words = re.findall(r"\w+", folded) or re.findall(r"\S+", folded)
        vector = [0.0] * 256
        for word in words:
            # Python's built-in hash() changes between processes.
            slot = hashlib.blake2s(word.encode("utf-8"), digest_size=1).digest()[0]
            vector[slot] += 1.0
        return vector


@dataclass(frozen=True, slots=True)
class Ollama:
    """Use a trusted Ollama service on loopback with an installed embedding model."""

    model: str

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not re.fullmatch(r"\S+", self.model):
            raise ValueError("Expected an Ollama model name without whitespace")

    @property
    def space(self) -> str:
        # Assign a new name if you replace a model's weights.
        return f"ollama:embed:v1:{self.model}"

    def query(self, text: str) -> list[float]:
        return self.embed([text])[0]

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        for text in texts:
            _check(text)
        body = json.dumps({"model": self.model, "input": texts, "truncate": False}).encode()
        # A direct HTTPConnection ignores proxy variables and never follows redirects.
        connection = HTTPConnection("127.0.0.1", 11434, timeout=60)
        try:
            connection.request("POST", "/api/embed", body, {"Content-Type": "application/json"})
            with connection.getresponse() as response:
                if response.status != 200:
                    raise RuntimeError(
                        f"Ollama returned HTTP {response.status}. Check the model and input size."
                    )
                data = response.read(_MAX_BYTES + 1)
                if len(data) > _MAX_BYTES:
                    raise RuntimeError("Ollama response exceeds 16 MiB. Reduce the batch size.")
                if response.length:
                    raise RuntimeError("Incomplete Ollama response")
        except (OSError, HTTPException) as exc:
            # Provider errors can contain fragments of a request or response.
            raise RuntimeError(
                f"Ollama request to 127.0.0.1:11434 failed ({type(exc).__name__})"
            ) from None
        finally:
            connection.close()

        try:
            payload = json.loads(data.decode("utf-8"))
        except (ValueError, RecursionError):
            raise RuntimeError("Invalid JSON in Ollama response") from None
        rows = payload.get("embeddings") if isinstance(payload, dict) else None
        if (
            not isinstance(rows, list)
            or len(rows) != len(texts)
            or any(not isinstance(row, list) for row in rows)
        ):
            raise RuntimeError("Expected one Ollama embedding per input")
        return rows
