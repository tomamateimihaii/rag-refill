"""Rehearse a policy update, a failed refresh and a restart without a model server."""

from pathlib import Path
from tempfile import TemporaryDirectory

from .encoders import Lexical
from .index import Index


class _Outage(RuntimeError):
    """Simulated embedding service failure."""


class _Metered(Lexical):
    def __init__(self, *, fail_after: int | None = None):
        self.fail_after = fail_after
        self.completed: list[str] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self.fail_after is not None and len(self.completed) >= self.fail_after:
            raise _Outage
        vectors = super().embed(texts)
        self.completed.extend(texts)
        return vectors


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"Demo failed: {message}")


def demo() -> dict[str, object]:
    """Run all four stages against an isolated, disposable SQLite database."""
    with TemporaryDirectory(prefix="rag-refill-") as directory:
        base = Path(directory)
        db = base / "store.sqlite3"
        root = base / "docs"
        root.mkdir()
        returns = root / "returns.md"
        delivery = root / "delivery.md"
        rewards = root / "rewards.txt"
        shared = "Contact support with your order number."
        tracking = "Tracking is available after dispatch."
        expired = "Reward points expire in March."
        old = "Returns are accepted for 14 days."
        current = "Returns are accepted for 30 days."
        future = "Returns are accepted for 60 days."
        pickup = "Pickup is available at the North depot."

        returns.write_text(f"{old}\n\n{shared}", encoding="utf-8")
        delivery.write_text(f"{tracking}\n\n{shared}", encoding="utf-8")
        rewards.write_text(expired, encoding="utf-8")
        meter = _Metered()
        index = Index(db, meter)
        initial = index.sync(root)
        shared_hits = [hit for hit in index.search(shared) if hit.text == shared]
        _require(len(shared_hits) == 1, "expected one result for the repeated paragraph")
        sources = shared_hits[0].sources
        _require({s.path for s in sources} == {"delivery.md", "returns.md"}, "missing citation")
        _require(len(meter.completed) == initial.embedded == 4, "duplicate embedding request")

        # A rename changes citations but costs nothing in embedding work.
        shipping = delivery.rename(root / "shipping.md")
        rewards.unlink()
        returns.write_text(f"{current}\n\n{shared}", encoding="utf-8")
        meter.completed.clear()
        update = index.sync(root)
        _require(meter.completed == [current], "expected only the edited paragraph")
        renamed = index.search(tracking, limit=1)
        _require(
            bool(renamed) and [s.path for s in renamed[0].sources] == ["shipping.md"],
            "stale citation after rename",
        )
        for stale in (old, expired):
            _require(
                all(h.text != stale for h in index.search(stale)), "removed text still visible"
            )

        returns.write_text(f"{future}\n\n{shared}", encoding="utf-8")
        shipping.write_text(f"{tracking}\n\n{shared}\n\n{pickup}", encoding="utf-8")
        flaky = _Metered(fail_after=1)
        try:
            Index(db, flaky).sync(root, batch_size=1)
        except _Outage:
            pass
        else:
            raise RuntimeError("Demo failed: expected a simulated outage on batch two")

        # Reopen the database. Only the durable checkpoint can save work now.
        resumed = _Metered()
        fresh = Index(db, resumed)
        pending = fresh.plan(root)
        before = fresh.search("returns", limit=1)
        _require(bool(before) and before[0].text == current, "lost the last published policy")
        _require(pending.generation == update.generation, "published an incomplete refresh")
        _require(len(flaky.completed) == pending.to_embed == 1, "missing batch checkpoint")
        staged = flaky.completed[0]
        _require(all(h.text != staged for h in fresh.search(staged)), "partial refresh visible")
        retry = fresh.sync(root, batch_size=1)
        _require(
            len(resumed.completed) == 1
            and set(flaky.completed + resumed.completed) == {future, pickup},
            "retry repeated or omitted an embedding",
        )
        after = fresh.search("returns", limit=1)
        _require(bool(after) and after[0].text == future, "retry did not publish the new policy")
        return {
            "initial": {
                "generation": initial.generation,
                "passages": initial.plan.passages,
                "embedded": initial.embedded,
                "shared_sources": len(sources),
            },
            "update": {
                "generation": update.generation,
                "embedded": update.embedded,
                "reused": update.plan.reused,
                "pruned": update.plan.to_prune,
                "renamed_to": renamed[0].sources[0].path,
            },
            "interrupted": {
                "generation": pending.generation,
                "checkpointed": len(flaky.completed),
                "remaining": pending.to_embed,
                "answer": before[0].text,
            },
            "retry": {
                "generation": retry.generation,
                "embedded": retry.embedded,
                "answer": after[0].text,
            },
        }
