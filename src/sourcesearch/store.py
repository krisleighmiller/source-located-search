"""Read-only store over the prebuilt plain database.

Opens the database read-only, exposes lexical/vector/hybrid search, source context
inspection, and provenance lookups. No sqlite-vec, no embedding, no writes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from sourcesearch.schema import open_readonly
from sourcesearch.retrieval import (
    MAX_TOP_K,
    ChunkContext,
    SearchResponse,
    StoredChunk,
    execute_search,
    require_non_negative_int,
    require_positive_int,
)


class SourceStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.conn = open_readonly(self.db_path)
        self._meta = {
            str(r["key"]): str(r["value"])
            for r in self.conn.execute("SELECT key, value FROM meta").fetchall()
        }

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        return self._meta.get(key, default)

    def dimensions(self) -> int:
        return int(self._meta.get("dimensions", 0) or 0)

    # -- search -------------------------------------------------------------

    def search(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        top_k: int = 5,
        query_vector: np.ndarray | None = None,
        query_chunk_id: int | None = None,
        category: str | None = None,
        author: str | None = None,
        doc_id: str | None = None,
        rrf_k: int = 60,
    ) -> SearchResponse:
        """Search with 'vector', 'bm25', or 'hybrid' (RRF) mode.

        For search-by-example, pass ``query_chunk_id``; its stored vector is reused as
        the query vector, so no embedding is computed at query time.
        """
        if query_chunk_id is not None:
            if query_vector is not None:
                raise ValueError("pass query_vector or query_chunk_id, not both")
            query_vector = self.get_vector(query_chunk_id)
        return execute_search(
            self.conn,
            query,
            expected_dims=self.dimensions(),
            fts_tokenizer=self.get_meta("fts_tokenizer", "porter") or "porter",
            query_vector=query_vector,
            top_k=top_k,
            mode=mode,
            category=category,
            author=author,
            doc_id=doc_id,
            rrf_k=rrf_k,
        )

    def get_vector(self, chunk_id: int) -> np.ndarray:
        require_positive_int(chunk_id, "chunk_id")
        row = self.conn.execute(
            "SELECT embedding FROM vectors WHERE chunk_id = ?", (chunk_id,)
        ).fetchone()
        if row is None:
            raise ValueError(f"no vector for chunk_id {chunk_id}")
        return np.frombuffer(bytes(row["embedding"]), dtype="<f4").copy()

    # -- provenance ---------------------------------------------------------

    def list_documents(self) -> list[tuple[str, str]]:
        rows = self.conn.execute(
            "SELECT doc_id, source_path FROM documents ORDER BY doc_id"
        ).fetchall()
        return [(str(r["doc_id"]), str(r["source_path"])) for r in rows]

    def get_document_state_by_source(self, source_path: str) -> tuple[str, str, str] | None:
        """Return (doc_id, sha256, fingerprint) for an indexed source_path, if present."""
        row = self.conn.execute(
            "SELECT doc_id, sha256, fingerprint FROM documents WHERE source_path = ?",
            (source_path,),
        ).fetchone()
        if row is None:
            return None
        return str(row["doc_id"]), str(row["sha256"]), str(row["fingerprint"])

    def get_chunk_context(
        self,
        *,
        chunk_id: int | None = None,
        doc_id: str | None = None,
        chunk_index: int | None = None,
        window: int = 1,
    ) -> ChunkContext:
        """Fetch a target chunk and +-window neighboring chunks in document order."""
        require_non_negative_int(window, "window", max_value=MAX_TOP_K)
        by_id = chunk_id is not None and doc_id is None and chunk_index is None
        by_doc = chunk_id is None and doc_id is not None and chunk_index is not None
        if not (by_id or by_doc):
            raise ValueError("specify either chunk_id alone or both doc_id and chunk_index")

        if by_id:
            require_positive_int(chunk_id, "chunk_id")
            target_row = self.conn.execute(
                """
                SELECT c.id AS chunk_id, c.document_id, c.chunk_index,
                       d.doc_id, d.title, d.author, d.language, d.category,
                       d.source_path, d.metadata_json
                FROM chunks c JOIN documents d ON d.id = c.document_id
                WHERE c.id = ?
                """,
                (chunk_id,),
            ).fetchone()
        else:
            clean_doc_id = (doc_id or "").strip()
            if not clean_doc_id:
                raise ValueError("doc_id must be a non-empty string")
            require_non_negative_int(chunk_index, "chunk_index")
            target_row = self.conn.execute(
                """
                SELECT c.id AS chunk_id, c.document_id, c.chunk_index,
                       d.doc_id, d.title, d.author, d.language, d.category,
                       d.source_path, d.metadata_json
                FROM chunks c JOIN documents d ON d.id = c.document_id
                WHERE d.doc_id = ? AND c.chunk_index = ?
                """,
                (clean_doc_id, chunk_index),
            ).fetchone()

        if target_row is None:
            raise ValueError("chunk not found")

        doc_pk = int(target_row["document_id"])
        target_cid = int(target_row["chunk_id"])
        target_idx = int(target_row["chunk_index"])

        total_doc_chunks = int(
            self.conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE document_id = ?", (doc_pk,)
            ).fetchone()[0]
        )
        lo = max(0, target_idx - window)
        hi = target_idx + window
        neighbor_rows = self.conn.execute(
            """
            SELECT id AS chunk_id, chunk_index, section, text, char_start, char_end, word_count
            FROM chunks
            WHERE document_id = ? AND chunk_index BETWEEN ? AND ?
            ORDER BY chunk_index ASC
            """,
            (doc_pk, lo, hi),
        ).fetchall()

        try:
            raw_meta = json.loads(str(target_row["metadata_json"] or "{}"))
            doc_meta = raw_meta if isinstance(raw_meta, dict) else {}
        except json.JSONDecodeError:
            doc_meta = {}

        chunks = [
            StoredChunk(
                chunk_id=int(r["chunk_id"]),
                chunk_index=int(r["chunk_index"]),
                section=str(r["section"]),
                text=str(r["text"]),
                char_start=int(r["char_start"]),
                char_end=int(r["char_end"]),
                word_count=int(r["word_count"]),
                is_target=int(r["chunk_id"]) == target_cid,
            )
            for r in neighbor_rows
        ]

        return ChunkContext(
            doc_id=str(target_row["doc_id"]),
            title=str(target_row["title"]),
            author=str(target_row["author"]),
            language=str(target_row["language"]),
            category=str(target_row["category"]),
            source_path=str(target_row["source_path"]),
            metadata=doc_meta,
            target_chunk_id=target_cid,
            target_chunk_index=target_idx,
            window=window,
            total_document_chunks=total_doc_chunks,
            chunks=chunks,
        )

    def stats(self) -> dict[str, Any]:
        doc_count = int(self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
        chunk_count = int(self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        vec_count = int(self.conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0])
        return {
            "db_path": str(self.db_path),
            "schema_version": self.get_meta("schema_version"),
            "embedding_model": self.get_meta("embedding_model"),
            "dimensions": self.dimensions(),
            "chunker": self.get_meta("chunker"),
            "cleaner": self.get_meta("cleaner"),
            "fts_tokenizer": self.get_meta("fts_tokenizer", "porter"),
            "documents": doc_count,
            "chunks": chunk_count,
            "vectors": vec_count,
        }

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "SourceStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
