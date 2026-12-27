# RAG Refill

**Keep your document search working when an embedding batch fails.** RAG Refill
is a Python library and CLI for agents that search a small folder of Markdown
or text files. It saves completed embedding batches in SQLite. Search continues
to use the previous complete index until the new one is ready.

If a paragraph moves or appears in five manuals, embed it once and keep every
citation. Edit one paragraph and `plan` tells you how many new vectors you need
before contacting a model.

## Try a failed update in a minute

With Git and Python 3.11+ in a fresh virtual environment, run

```sh
python -m pip install git+https://github.com/tomamateimihaii/rag-refill.git
rag-refill demo
```

The [offline demo](src/rag_refill/demo.py) creates a disposable store, checks
the returned passages at each step and exits with an error on any mismatch.
It needs no API key, model download or third-party runtime dependency.

| What happens | What the agent can retrieve | New vectors saved |
| --- | --- | ---: |
| Index five passages with a repeated footer | 14-day returns policy, both citations for the footer | 4 |
| Edit the policy, rename a file and retire a page | 30-day policy, updated paths, no retired page | 1 |
| Start a two-paragraph update and fail the second batch | The complete 30-day policy still answers searches | 1 |
| Reopen the database and retry | 60-day policy and new pickup details | 1 |

The demo uses hashed word counts, so it tests update behavior independently
of model quality. For semantic search, use the [Ollama option](#use-ollama)
or supply a Python encoder.

## Search your documents

From a checkout, use the [sample handbook](examples/handbook) or substitute
your own folder. The CLI defaults to `rag-refill.sqlite3` in the current
working directory. Use the same `--db` path on each command.

```sh
git clone https://github.com/tomamateimihaii/rag-refill.git
cd rag-refill
python -m pip install .
rag-refill plan examples/handbook
rag-refill sync examples/handbook --batch-size 2
rag-refill search "pickup hours" --limit 1 --json
rag-refill plan examples/handbook --check
```

The handbook has six passages, five unique texts and a shared paragraph with
two citations. The first search returns the pickup hours and a character
range in `pickup.txt`. Edit the hours in your copy, run `plan` again, then
`sync`. The unedited paragraphs need no new vectors.

| Command | Behavior |
| --- | --- |
| `plan ROOT` | Read files and inspect cache metadata. Show added, modified and removed source paths. No model calls or new database. |
| `sync ROOT` | Checkpoint each batch, recheck source passages, then replace searchable text and citations in one transaction. Retry with the same command after a failure. |
| `search QUERY` | Rank distinct passages by cosine similarity, with every source range grouped under its text. A query uses one query vector for a nonempty index. |
| `demo` | Exercise initial ingestion, updates, a simulated outage and a restart in a temporary directory. |

All commands support `--json`. A successful command exits 0. Use
`plan --check` in CI to exit 1 if a refresh is pending. Bad arguments, model
failures, unreadable sources and refresh conflicts exit 2. A successful
`sync --json` returns the previous plan, the resulting generation, and counts
of newly embedded texts and completed batches. A no-op keeps its generation.

### Compare with a clean rebuild

```sh
python examples/compare.py
```

[This script](examples/compare.py) copies the passages into a temporary
directory, appends one paragraph, renames a document and removes another.
It checks all returned text, scores and citations against a fresh database.
With the bundled handbook it computes **one** new vector and reuses four.
The clean rebuild computes five. Pass a folder of at least three nonempty
documents to repeat the comparison on your own material. The script uses the
offline encoder. Counts measure embedding inputs, not latency or provider cost.

## Use Ollama

With a trusted Ollama service and an installed embedding model, choose a
separate database for semantic search.

```sh
rag-refill plan examples/handbook --db semantic.sqlite3 --ollama embeddinggemma
rag-refill sync examples/handbook --db semantic.sqlite3 --ollama embeddinggemma
rag-refill search "When can I collect my order?" --db semantic.sqlite3 --ollama embeddinggemma
```

The adapter sends new passages and queries to the
[Ollama embed endpoint](https://docs.ollama.com/api/embed) on
`127.0.0.1:11434`. It sets `truncate=false`, rejects redirects and has a
60-second socket timeout and a 16 MiB response limit. Use a smaller
`--max-chars` or `--batch-size` if needed. A character limit cannot guarantee
a token limit. For private data verify that the server runs your model
locally. Ollama can route [cloud models](https://docs.ollama.com/cloud)
through its local API. The automated tests use simulated HTTP responses.

The encoder identity includes the model name. Assign a **new name** if you
replace weights or change preprocessing. To switch encoders in one database,
inspect the plan first, then use `sync --replace-encoder`. After a successful
switch, old vectors are pruned. Until then, search with the previous encoder.

## Retrieve passages in Python

```python
from rag_refill import Index

index = Index("handbook.sqlite3")
plan = index.plan("examples/handbook")
print(plan.to_embed, plan.reused, plan.removed)
result = index.sync("examples/handbook", batch_size=2)

for hit in index.search("pickup hours", limit=1):
    print(hit.text)
    for source in hit.sources:
        print(source.path, source.start, source.end)
```

To use a different model, pass `Index(path, encoder)`. Implement the
[Encoder protocol](src/rag_refill/encoders.py) with these three members.

- `space` is a stable string identifying model revision, dimensions and preprocessing.
- `embed(texts: list[str]) -> list[list[float]]` returns one vector per text in input order.
- `query(text: str) -> list[float]` embeds a query into that same space.

Vectors must be finite, nonzero and of consistent dimension. The index
validates each complete batch before saving it. A provider with out-of-order
responses must reorder them in its adapter. Successful batches can be
reused on restart. A failed batch or a crash between a model response and
its checkpoint can repeat provider work.

## Storage and limits

- **One folder per database.** Use a local disk with SQLite locking. The
  database stores the absolute folder path, plaintext passages, relative
  paths, character offsets and vectors. Protect it like your documents.
  Checkpointed vectors persist until a successful sync prunes unused ones.
  Removal from search does not guarantee erasure from disk.
- **Input.** The reader scans visible `.md`, `.markdown` and `.txt` files
  recursively. It skips dot entries, Windows hidden entries, symbolic links
  and junctions. A missing root, invalid UTF-8 or failed traversal aborts the
  refresh. Inspect removals in the plan. An empty replacement requires
  `--allow-empty` or `allow_empty=True`.
- **Citations.** Decode with `utf-8-sig` and normalize newlines to LF. Slice
  the resulting string with `text[start:end]` using zero-based character
  offsets. Blank lines separate paragraphs. Long paragraphs split at line
  or word boundaries where possible, capped at `--max-chars` (default 1200).
  The cache key combines encoder identity with a SHA-256 digest of the exact
  resulting passage. The source path is tracked separately.
- **Consistency.** An update checks for changed passages again before
  publication. Another writer advancing the database revision aborts a
  stale refresh. Retry after concurrent edits settle. SQLite can recover an
  interrupted transaction on the next access. The filesystem scan cannot
  freeze a changing source tree. Search results describe the published copy.
- **Scale.** Refreshes rescan files, and search loads active vectors into
  memory for exact cosine ranking. The default 256-bin lexical encoder can
  have word collisions. Inspect scores before passing passages to an agent.
  This design targets small, trusted document collections.

## Why this exists

An [OpenRAG feature request](https://github.com/langflow-ai/openrag/issues/1681)
describes the cost of recomputing unchanged chunks. A
[LlamaIndex issue](https://github.com/run-llama/llama_index/issues/22639)
shows how failed re-ingestion can leave an earlier document unavailable.
RAG Refill implements a standalone local workflow for those two cases.

## Test locally

```sh
python -m pip install .
python -W error -m unittest discover -s tests -v
python examples/compare.py
```

The suite includes interrupted SQLite writes, concurrent refreshes, model
switches, invalid vectors, shifted Unicode citations and CLI exit codes.

[MIT license](LICENSE)
