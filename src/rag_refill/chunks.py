"""Read a local document tree as independent, source-addressable paragraphs."""

from __future__ import annotations

import os
import stat
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Passage:
    """A slice [start:end] of a UTF-8 document with BOM removed and LF newlines."""

    path: str
    start: int
    end: int
    text: str


def _link(info: os.stat_result) -> bool:
    # Path.is_junction only exists from Python 3.12 onwards.
    return stat.S_ISLNK(info.st_mode) or (
        os.name == "nt" and info.st_reparse_tag == stat.IO_REPARSE_TAG_MOUNT_POINT
    )


def _documents(directory: Path) -> Iterator[Path]:
    # Explicit traversal propagates errors that glob can hide. A missed subtree
    # would otherwise look like a set of deletions during the next refresh.
    for path in directory.iterdir():
        if path.name.startswith("."):
            continue
        info = path.lstat()
        if _link(info) or (
            os.name == "nt" and info.st_file_attributes & stat.FILE_ATTRIBUTE_HIDDEN
        ):
            continue
        if stat.S_ISDIR(info.st_mode):
            yield from _documents(path)
        elif stat.S_ISREG(info.st_mode) and path.suffix.lower() in {".md", ".markdown", ".txt"}:
            yield path


def _paragraphs(text: str) -> Iterator[tuple[int, int]]:
    start = offset = 0
    for line in text.splitlines(keepends=True):
        if line.isspace():
            if start < offset:
                yield start, offset
            start = offset + len(line)
        offset += len(line)
    if start < offset:
        yield start, offset


def _split(path: str, text: str, start: int, end: int, limit: int) -> Iterator[Passage]:
    while end > start and text[end - 1].isspace():
        end -= 1
    while start < end:
        while start < end and text[start].isspace():
            start += 1
        if start == end:
            break

        stop = min(start + limit, end)
        if stop < end:
            newline = text.rfind("\n", start, stop + 1)
            if newline != -1:
                stop = newline
            else:
                # A word longer than the limit needs a hard split.
                for i in range(stop, start, -1):
                    if text[i].isspace():
                        stop = i
                        break
        while text[stop - 1].isspace():
            stop -= 1
        yield Passage(path, start, stop, text[start:stop])
        start = stop


def read_tree(root: Path, max_chars: int = 1200) -> tuple[Passage, ...]:
    """Read visible Markdown and text files in relative-path and character order.

    Each paragraph starts fresh so edits cannot shift chunk boundaries downstream.
    Whitespace around each passage is excluded from both text and offsets.
    """
    if type(max_chars) is not int or max_chars < 1:
        raise ValueError("max_chars must be a positive integer")
    root = Path(root)
    info = root.lstat()
    if _link(info) or not stat.S_ISDIR(info.st_mode):
        raise NotADirectoryError(f"Expected a directory without a link at the root: {root}")

    passages: list[Passage] = []
    for path in sorted(_documents(root), key=lambda p: p.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix()
        try:
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as error:
            raise ValueError(f"Expected UTF-8 in {relative}") from error
        for start, end in _paragraphs(text):
            passages.extend(_split(relative, text, start, end, max_chars))
    return tuple(passages)
