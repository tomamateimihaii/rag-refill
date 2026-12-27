"""Short SQLite transactions. No embedding request holds a write lock."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from .chunks import Passage

_APP_ID = 0x52414746
_VERSION = 1
_SCHEMA = (
    """CREATE TABLE state(
        id INTEGER PRIMARY KEY CHECK(id=1), revision INTEGER NOT NULL,
        generation INTEGER NOT NULL, root TEXT NOT NULL, space TEXT NOT NULL
    )""",
    """CREATE TABLE vectors(
        space TEXT NOT NULL, digest TEXT NOT NULL, data BLOB NOT NULL,
        PRIMARY KEY(space, digest)
    ) WITHOUT ROWID""",
    "CREATE TABLE texts(digest TEXT PRIMARY KEY, body TEXT NOT NULL) WITHOUT ROWID",
    """CREATE TABLE sources(
        path TEXT NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL,
        digest TEXT NOT NULL REFERENCES texts(digest),
        PRIMARY KEY(path, start)
    ) WITHOUT ROWID""",
)


class Conflict(RuntimeError):
    """The source or database changed after the initial scan."""


@dataclass
class Snapshot:
    revision: int = 0
    generation: int = 0
    root: str = ""
    space: str = ""
    sources: dict[str, list[tuple[int, int, str]]] = field(default_factory=dict)
    available: set[str] = field(default_factory=set)
    total: int = 0
    dimensions: int = 0


@contextmanager
def _transaction(
    path: Path, *, writing: bool = False, create_for: str = ""
) -> Iterator[sqlite3.Connection]:
    # SQLite must be able to roll back a hot journal after a writer dies,
    # even when the first subsequent command is a search or a plan.
    recover = path.with_name(path.name + "-journal").exists()
    mode = "rwc" if create_for else "rw" if writing or recover else "ro"
    db = sqlite3.connect(path.as_uri() + "?mode=" + mode, uri=True, isolation_level=None)
    try:
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA trusted_schema = OFF")
        db.execute("BEGIN IMMEDIATE" if writing else "BEGIN")
        app = db.execute("PRAGMA application_id").fetchone()[0]
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if (
            create_for
            and app == version == 0
            and not db.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone()
        ):
            for sql in _SCHEMA:
                db.execute(sql)
            db.execute("INSERT INTO state VALUES(1,0,0,?,'')", (create_for,))
            db.execute(f"PRAGMA application_id = {_APP_ID}")
            db.execute(f"PRAGMA user_version = {_VERSION}")
        elif app != _APP_ID or version != _VERSION:
            raise ValueError("Unrecognized database or unsupported RAG Refill schema version")
        yield db
        db.execute("COMMIT")
    finally:
        db.close()  # Rolls back an unfinished transaction, including on interruption.


def _state(db: sqlite3.Connection) -> Snapshot:
    row = db.execute("SELECT revision, generation, root, space FROM state WHERE id=1").fetchone()
    if row is None:
        raise ValueError("Missing index state")
    return Snapshot(*row)


def _sources(db: sqlite3.Connection, state: Snapshot) -> None:
    for name, start, end, digest in db.execute(
        "SELECT path, start, end, digest FROM sources ORDER BY path, start"
    ):
        state.sources.setdefault(name, []).append((start, end, digest))


def inspect(path: Path, space: str) -> Snapshot:
    # The first transaction may have died before it wrote a single page.
    if not path.exists() or (path.is_file() and path.stat().st_size == 0):
        return Snapshot()
    with _transaction(path) as db:
        state = _state(db)
        _sources(db, state)
        state.total = db.execute("SELECT count(*) FROM vectors").fetchone()[0]
        for digest, size in db.execute(
            "SELECT digest, length(data) FROM vectors WHERE space=?", (space,)
        ):
            if size <= 0 or size % 8 or state.dimensions not in (0, size // 8):
                raise ValueError("Cached vectors have inconsistent dimensions")
            state.dimensions = size // 8
            state.available.add(digest)
        return state


@contextmanager
def _write(path: Path, root: str, revision: int) -> Iterator[sqlite3.Connection]:
    # Revision also advances on partial batches. A slow writer must never publish an
    # obsolete plan or delete another writer's freshly checkpointed vectors.
    with _transaction(path, writing=True, create_for=root if revision == 0 else "") as db:
        state = _state(db)
        if state.revision != revision or state.root != root:
            raise Conflict("Another refresh changed the index. Run sync again.")
        db.execute("UPDATE state SET revision=revision+1")
        yield db


def checkpoint(path: Path, root: str, revision: int, space: str, vectors: dict[str, bytes]) -> None:
    with _write(path, root, revision) as db:
        db.executemany(
            "INSERT INTO vectors VALUES(?,?,?)",
            ((space, digest, data) for digest, data in vectors.items()),
        )


def publish(
    path: Path,
    root: str,
    revision: int,
    space: str,
    texts: dict[str, str],
    entries: list[tuple[Passage, str]],
) -> None:
    with _write(path, root, revision) as db:
        db.execute("DELETE FROM sources")
        db.execute("DELETE FROM texts")
        db.executemany("INSERT INTO texts VALUES(?,?)", texts.items())
        db.executemany(
            "INSERT INTO sources VALUES(?,?,?,?)",
            ((p.path, p.start, p.end, digest) for p, digest in entries),
        )
        db.execute(
            "DELETE FROM vectors WHERE space <> ? OR digest NOT IN (SELECT digest FROM texts)",
            (space,),
        )
        if db.execute("SELECT count(*) FROM vectors").fetchone()[0] != len(texts):
            raise Conflict("A vector went missing before publication. Run sync again.")
        db.execute("UPDATE state SET space=?, generation=generation+1", (space,))


def load(
    path: Path, space: str
) -> tuple[dict[str, list[tuple[int, int, str]]], list[tuple[str, str, bytes]]]:
    if not path.exists():
        raise ValueError("No searchable generation. Run sync first.")
    with _transaction(path) as db:
        state = _state(db)
        if not state.generation:
            raise ValueError("No searchable generation. Run sync first.")
        if state.space != space:
            raise ValueError(f"Search needs the active encoder space {state.space!r}")
        _sources(db, state)
        rows = db.execute(
            "SELECT t.digest, t.body, v.data FROM texts t "
            "LEFT JOIN vectors v ON t.digest=v.digest AND v.space=? ORDER BY t.digest",
            (space,),
        ).fetchall()
        if any(row[2] is None for row in rows):
            raise ValueError("Missing active vector")
        return state.sources, rows
