# Source-Located Search

A search tool over a large document collection that returns the exact original passages
behind each result, tagged with where they came from, instead of a computer-written
answer. Every result can be checked against its source. If a source changes or
disappears, the tool says so rather than quietly showing stale or wrong information.

This repository is the *scaffolding*: the data and the sanitized read-side foundation
that a workspace agent builds the search tool on top of. It contains no model inference,
no answer synthesis, and no AI-agent tooling.

## What is here

- `corpus/` — 299 random English public-domain Project Gutenberg texts (see
  `corpus-manifest.json` for titles, authors, and SHA-256 digests). Each file is the
  public-domain body only: the Project Gutenberg header, credits block and licence
  footer are stripped, and line endings are LF, so the character offsets stored in the
  database index the shipped file exactly.
- `db/plain.db` — the prebuilt, dependency-free searchable database.
- `src/sourcesearch/` — the sanitized read-only search foundation (see below).
- `thesaurus/` — Moby Thesaurus II (public domain) for synonym expansion.

## The sanitized code (`src/sourcesearch/`)

Extracted from the MIT-licensed [CorpusVault](https://github.com/krisleighmiller/corpusvault)
project, keeping only the non-AI read/query/provenance layer:

- `schema.py` — plain SQLite schema and a read-only, defensively-configured open helper.
  Vectors are float32 BLOBs; there is no sqlite-vec dependency.
- `retrieval.py` — FTS5 (BM25) lexical search, NumPy brute-force vector search by
  example, and reciprocal-rank fusion (RRF), plus result models and validators.
- `store.py` — `SourceStore`: read-only search, source-context inspection, and
  provenance lookups.
- `provenance.py` — safe file intake and the sha256/fingerprint scheme for detecting
  changed or vanished sources.

Deliberately excluded (AI / infrastructure boundary): `embedder.py` (FastEmbed),
`eval.py` (retrieval evaluation/calibration), `mcp_server.py` (MCP), and the
sqlite-vec extension.

## The database

`plain.db` was built off-workspace with the full CorpusVault pipeline (299 Gutenberg
texts indexed), then exported to a plain, dependency-free form:

- `documents` — one row per book (doc_id, source_path, sha256, fingerprint, title, author).
- `chunks` — passages with exact source character offsets and section breadcrumbs.
- `chunks_fts` — FTS5 index for lexical/BM25 search.
- `vectors` — one float32 embedding per chunk, for search-by-example similarity.

Embeddings are precomputed off-workspace. Nothing in this repository generates an
embedding at query time.

## The success bar

A held-out benchmark of query variants, each mapped to a known source passage:
synonym-substituted ("fear" becomes "anxiety"), misspelled ("feer"), and
half-remembered or truncated. Success is the correct source passage retrieved in the
top-k results, targeting 100%, with no regression as variants are added. A second
guarantee backs it: no result without a source, and no silently stale source.

## Licenses

- `src/` — MIT (see `LICENSE`), derived from CorpusVault (MIT).
- `corpus/` — Project Gutenberg texts, public domain in the United States. The
  Project Gutenberg header, credits block and licence footer (which carry PG's
  trademark terms) are stripped by the cleaner; only the public-domain text ships.
  Titles, authors and ebook ids are kept as provenance in `corpus-manifest.json` and
  in the database's `documents` table.
- `thesaurus/` — Moby Thesaurus II, public domain (see `thesaurus/LICENSE.txt`).

## Runtime dependencies

- Python 3 standard library only (`sqlite3` incl. FTS5).
- NumPy (BSD-3-Clause), used for the vector similarity search; preinstalled in the
  RCS workspace and not bundled here.
