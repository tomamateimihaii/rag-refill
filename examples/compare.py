"""Compare a resumed local index to a clean rebuild after three simulated edits."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from rag_refill import Index, read_tree


def compare(folder: Path) -> None:
    docs = defaultdict(list)
    for passage in read_tree(folder):
        docs[passage.path].append(passage.text)
    if len(docs) < 3:
        raise ValueError("Choose a folder with at least three nonempty text documents")

    with TemporaryDirectory(prefix="rag-compare-") as directory:
        base = Path(directory)
        root = base / "copies"
        root.mkdir()
        # Copy only the passages. Keep the originals and their paths untouched.
        files = []
        for position, blocks in enumerate(docs.values()):
            copy = root / f"manual-{position}.md"
            copy.write_text("\n\n".join(blocks), encoding="utf-8")
            files.append(copy)
        warm = Index(base / "warm.sqlite3")
        initial = warm.sync(root)
        with files[0].open("a", encoding="utf-8") as file:
            file.write("\n\nSupport requests now use the Cedar queue.")
        files[1].rename(root / "renamed.md")
        files[-1].unlink()

        change = warm.sync(root)
        fresh = Index(base / "fresh.sqlite3")
        cold = fresh.sync(root)
        probes = ["support", "Cedar", "agent", "policy changes", "return orders"]
        for query in probes:
            count = cold.plan.unique_texts
            actual = warm.search(query, limit=count)
            if len(actual) != count or actual != fresh.search(query, limit=count):
                raise RuntimeError(f"Different retrieval results for {query!r}")

        print(f"Input       {len(files)} documents, {initial.embedded} distinct passages")
        print(f"Incremental {change.embedded} embedded, {change.plan.reused} reused")
        print(f"Clean build {cold.embedded} embedded")
        print(f"Matched     all scores, text and citations across {len(probes)} queries")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path(__file__).parent / "handbook")
    compare(parser.parse_args().folder)
