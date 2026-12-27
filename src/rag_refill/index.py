"""Plan, checkpoint, and publish one complete local retrieval index."""

from __future__ import annotations

import hashlib
import math
import struct
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from . import storage
from .chunks import Passage, read_tree
from .encoders import Encoder, Lexical


@dataclass(frozen=True)
class Plan:
    generation: int
    space: str
    space_changed: bool
    passages: int
    unique_texts: int
    reused: int
    to_embed: int
    to_prune: int
    added: tuple[str, ...]
    modified: tuple[str, ...]
    removed: tuple[str, ...]
    needs_sync: bool


@dataclass(frozen=True)
class Refresh:
    generation: int
    plan: Plan
    embedded: int
    batches: int


@dataclass(frozen=True, order=True)
class Source:
    path: str
    start: int
    end: int


@dataclass(frozen=True)
class Hit:
    text: str
    score: float
    sources: tuple[Source, ...]


@dataclass
class _Work:
    plan: Plan
    state: storage.Snapshot
    root: str
    passages: tuple[Passage, ...]
    entries: list[tuple[Passage, str]]
    texts: dict[str, str]
    missing: list[str]


def _unit(values: list[float], dimensions: int) -> list[float]:
    if not isinstance(values, list) or not values:
        raise ValueError("Expected a nonempty vector")
    if dimensions and len(values) != dimensions:
        raise ValueError(f"Expected {dimensions} dimensions, got {len(values)}")
    if any(type(x) not in (int, float) for x in values):
        raise ValueError("Expected numeric vector elements")
    try:
        norm = math.hypot(*values)
    except OverflowError as error:
        raise ValueError("Vector magnitude is too large") from error
    if not norm or not math.isfinite(norm):
        raise ValueError("Expected a finite nonzero vector")
    return [x / norm for x in values]


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Index:
    """One local SQLite database bound to one source folder."""

    def __init__(self, database: str | Path, encoder: Encoder | None = None):
        self.database = Path(database).resolve()
        if self.database.suffix.lower() in {".txt", ".md", ".markdown"}:
            raise ValueError("Keep the database separate from input documents")
        self.encoder = encoder if encoder is not None else Lexical()
        if not isinstance(self.encoder.space, str) or not self.encoder.space.strip():
            raise ValueError("An encoder must have a nonblank space identifier")

    def _prepare(self, root: Path, max_chars: int) -> _Work:
        space = self.encoder.space
        state = storage.inspect(self.database, space)
        canonical = str(root.resolve(strict=True))
        if state.root and state.root != canonical:
            raise ValueError("This database belongs to another source directory")
        passages = read_tree(root, max_chars)
        entries: list[tuple[Passage, str]] = []
        texts: dict[str, str] = {}
        layout: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
        for passage in passages:
            digest = _digest(passage.text)
            texts[digest] = passage.text
            entries.append((passage, digest))
            layout[passage.path].append((passage.start, passage.end, digest))

        old = state.sources
        added = tuple(sorted(layout.keys() - old.keys()))
        removed = tuple(sorted(old.keys() - layout.keys()))
        modified = tuple(sorted(k for k in old.keys() & layout.keys() if old[k] != layout[k]))
        missing = [key for key in texts if key not in state.available]
        reused = len(texts) - len(missing)
        prune = state.total - reused
        changed = bool(state.generation and state.space != space)
        plan = Plan(
            generation=state.generation,
            space=space,
            space_changed=changed,
            passages=len(passages),
            unique_texts=len(texts),
            reused=reused,
            to_embed=len(missing),
            to_prune=prune,
            added=added,
            modified=modified,
            removed=removed,
            needs_sync=not state.generation
            or bool(changed or added or removed or modified or missing or prune),
        )
        return _Work(plan, state, canonical, passages, entries, texts, missing)

    def plan(self, root: str | Path, *, max_chars: int = 1200) -> Plan:
        """Read the input and existing cache without contacting the encoder."""
        return self._prepare(Path(root).absolute(), max_chars).plan

    def sync(
        self,
        root: str | Path,
        *,
        max_chars: int = 1200,
        batch_size: int = 32,
        allow_empty: bool = False,
        replace_encoder: bool = False,
    ) -> Refresh:
        """Commit valid batches first. Replace searchable data only after every batch succeeds."""
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        directory = Path(root).absolute()
        work = self._prepare(directory, max_chars)
        plan = work.plan
        if not plan.needs_sync:
            return Refresh(plan.generation, plan, 0, 0)
        if not work.passages and not allow_empty:
            raise ValueError("No passages found. To publish an empty index, use --allow-empty.")
        if plan.space_changed and not replace_encoder:
            raise ValueError(
                "Encoder differs from the active index. Use --replace-encoder to switch."
            )

        dimensions = work.state.dimensions
        revision = work.state.revision
        batches = 0
        for offset in range(0, len(work.missing), batch_size):
            keys = work.missing[offset : offset + batch_size]
            rows = self.encoder.embed([work.texts[key] for key in keys])
            if not isinstance(rows, list) or len(rows) != len(keys):
                raise ValueError("Expected one vector per passage in input order")
            vectors: dict[str, bytes] = {}
            for key, row in zip(keys, rows, strict=True):
                unit = _unit(row, dimensions)
                dimensions = len(unit)
                vectors[key] = struct.pack(f"<{dimensions}d", *unit)
            if self.encoder.space != plan.space:
                raise storage.Conflict("The encoder changed during a batch")
            storage.checkpoint(self.database, work.root, revision, plan.space, vectors)
            revision += 1
            batches += 1

        # A long run can outlive a file edit. Recheck the passages and their citations.
        if (
            str(directory.resolve(strict=True)) != work.root
            or read_tree(directory, max_chars) != work.passages
        ):
            raise storage.Conflict("Source documents changed while embedding. Run sync again.")
        storage.publish(self.database, work.root, revision, plan.space, work.texts, work.entries)
        return Refresh(plan.generation + 1, plan, len(work.missing), batches)

    def search(self, query: str, *, limit: int = 5) -> list[Hit]:
        """Rank distinct texts by cosine similarity, retaining all active citations."""
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search text must be nonblank")
        space = self.encoder.space
        layout, rows = storage.load(self.database, space)
        if not rows:
            return []
        by_text: dict[str, list[Source]] = defaultdict(list)
        for path, spans in layout.items():
            for start, end, digest in spans:
                by_text[digest].append(Source(path, start, end))

        dimensions = len(rows[0][2]) // 8
        vector = _unit(self.encoder.query(query), dimensions)
        if self.encoder.space != space:
            raise storage.Conflict("The encoder changed during the query")
        hits: list[Hit] = []
        for digest, text, data in rows:
            if len(data) != len(vector) * 8 or not by_text[digest] or _digest(text) != digest:
                raise ValueError("Inconsistent vector or source data")
            cached = struct.unpack(f"<{dimensions}d", data)
            score = math.fsum(a * b for a, b in zip(vector, cached, strict=True))
            if not math.isfinite(score):
                raise ValueError("Invalid cached vector")
            hits.append(Hit(text, min(1.0, max(-1.0, score)), tuple(by_text[digest])))
        hits.sort(key=lambda hit: (-hit.score, hit.sources[0]))
        return hits[:limit]
