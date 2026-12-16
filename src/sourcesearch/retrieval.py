"""Read-side retrieval: FTS5 (BM25) lexical search, NumPy vector search by example,
and reciprocal-rank fusion (RRF).

Derived from CorpusVault's retrieval.py with the sqlite-vec KNN path replaced by a
NumPy brute-force cosine search over the plain ``vectors`` BLOB table. No model
inference, no sqlite-vec, no evaluation or calibration.
"""

from __future__ import annotations

import math
import re
import sqlite3
from dataclasses import dataclass
from typing import Any

import numpy as np

MAX_TOP_K = 1000
MAX_QUERY_CHARS = 16_384
_MAX_FTS_TOKENS = 64
SEARCH_MODES = frozenset({"vector", "bm25", "hybrid"})
VECTOR_MODES = frozenset({"vector", "hybrid"})

FTS_TOKENIZER_SPECS: dict[str, str] = {
    "porter": "porter unicode61",
    "unicode61": "unicode61",
    "trigram": "trigram",
}

_CANDIDATE_COLUMNS = """
    c.id AS chunk_id, c.chunk_index, c.section, c.text,
    c.char_start, c.char_end,
    d.doc_id, d.title, d.author, d.category, d.source_path
"""

FTS_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_FTS_TRIGRAM_TOKEN_RE = re.compile(r"[^\s\"'(),;!?\[\]{}<>]+", re.UNICODE)
_QUOTED_SPAN_RE = re.compile(r'"([^"]+)"')
FTS_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "has", "have", "in", "into", "is", "it", "its", "of", "on", "or",
        "that", "the", "their", "this", "to", "was", "were", "what",
        "when", "where", "which", "who", "will", "with",
    }
)


@dataclass(frozen=True)
class SearchResult:
    chunk_id: int
    doc_id: str
    title: str
    author: str
    category: str
    source_path: str
    section: str
    chunk_index: int
    char_start: int
    char_end: int
    text: str
    score: float
    cosine_distance: float | None = None
    bm25_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "author": self.author,
            "category": self.category,
            "source_path": self.source_path,
            "section": self.section,
            "chunk_index": self.chunk_index,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "score": round(self.score, 5),
            "cosine_distance": (
                round(self.cosine_distance, 4) if self.cosine_distance is not None else None
            ),
            "text": self.text,
        }


@dataclass(frozen=True)
class SearchResponse:
    query: str
    mode: str
    results: list[SearchResult]
    best_cosine_distance: float | None
    rejected_as_low_confidence: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "mode": self.mode,
            "best_cosine_distance": self.best_cosine_distance,
            "rejected_as_low_confidence": self.rejected_as_low_confidence,
            "results": [r.to_dict() for r in self.results],
        }


@dataclass(frozen=True)
class StoredChunk:
    chunk_id: int
    chunk_index: int
    section: str
    text: str
    char_start: int
    char_end: int
    word_count: int
    is_target: bool = False


@dataclass(frozen=True)
class ChunkContext:
    doc_id: str
    title: str
    author: str
    language: str
    category: str
    source_path: str
    metadata: dict[str, Any]
    target_chunk_id: int
    target_chunk_index: int
    window: int
    total_document_chunks: int
    chunks: list[StoredChunk]

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "author": self.author,
            "language": self.language,
            "category": self.category,
            "source_path": self.source_path,
            "metadata": dict(self.metadata),
            "target_chunk_id": self.target_chunk_id,
            "target_chunk_index": self.target_chunk_index,
            "window": self.window,
            "total_document_chunks": self.total_document_chunks,
            "chunks": [c.__dict__ for c in self.chunks],
        }


def require_positive_int(value: Any, name: str, *, max_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1 or (
        max_value is not None and value > max_value
    ):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def require_non_negative_int(value: Any, name: str, *, max_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or (
        max_value is not None and value > max_value
    ):
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def validate_non_negative_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return float(value)


def safe_fts_query(query: str, *, fts_tokenizer: str = "porter") -> str:
    """Convert arbitrary Unicode user input into a safe FTS5 OR query."""
    tok_mode = fts_tokenizer.strip().lower()

    if tok_mode == "trigram":
        raw_tokens = _FTS_TRIGRAM_TOKEN_RE.findall(query)
        tokens = [
            cleaned
            for raw in raw_tokens
            if (cleaned := raw.strip(".:+*^~=-/\\|@#$%&"))
            and any(c.isalnum() for c in cleaned)
        ]
    else:
        tokens = FTS_TOKEN_RE.findall(query)

    if not tokens:
        return ""

    seen: set[str] = set()
    unique: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            unique.append(tok)

    if tok_mode == "porter":
        quoted_words: set[str] = set()
        if query.count('"') >= 2 and query.count('"') % 2 == 0:
            for m in _QUOTED_SPAN_RE.finditer(query):
                quoted_words.update(w.lower() for w in FTS_TOKEN_RE.findall(m.group(1)))
        content = [tok for tok in unique if tok.lower() not in FTS_STOPWORDS or tok.lower() in quoted_words]
        chosen = (content if content else unique)[:_MAX_FTS_TOKENS]
    else:
        chosen = unique[:_MAX_FTS_TOKENS]

    return " OR ".join(f'"{tok.replace(chr(34), chr(34) * 2)}"' for tok in chosen)


def escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _metadata_filter_sql(*, category: str | None, author: str | None, doc_id: str | None):
    clauses: list[str] = []
    params: list[Any] = []
    if category:
        clauses.append("d.category = ?")
        params.append(category)
    if author:
        clauses.append(r"d.author LIKE ? ESCAPE '\\'")
        params.append(f"%{escape_like(author)}%")
    if doc_id:
        clauses.append("d.doc_id = ?")
        params.append(doc_id)
    return clauses, params


def _row_to_result(row: sqlite3.Row, *, score: float, cosine_distance: float | None, bm25_score: float | None) -> SearchResult:
    return SearchResult(
        chunk_id=int(row["chunk_id"]),
        doc_id=str(row["doc_id"]),
        title=str(row["title"]),
        author=str(row["author"]),
        category=str(row["category"]),
        source_path=str(row["source_path"]),
        section=str(row["section"]),
        chunk_index=int(row["chunk_index"]),
        char_start=int(row["char_start"]),
        char_end=int(row["char_end"]),
        text=str(row["text"]),
        score=score,
        cosine_distance=cosine_distance,
        bm25_score=bm25_score,
    )


def _load_vectors(conn: sqlite3.Connection, chunk_ids: list[int] | None = None):
    if chunk_ids is not None and not chunk_ids:
        return np.empty((0, 0), dtype="<f4"), []
    if chunk_ids is not None:
        ph = ",".join("?" * len(chunk_ids))
        rows = conn.execute(
            f"SELECT chunk_id, embedding FROM vectors WHERE chunk_id IN ({ph})", chunk_ids
        ).fetchall()
    else:
        rows = conn.execute("SELECT chunk_id, embedding FROM vectors").fetchall()
    if not rows:
        return np.empty((0, 0), dtype="<f4"), []
    ids = [int(r["chunk_id"]) for r in rows]
    mat = np.stack([np.frombuffer(bytes(r["embedding"]), dtype="<f4") for r in rows])
    return mat, ids


def _cosine_topk(mat: np.ndarray, ids: list[int], query_vec: np.ndarray, limit: int):
    if mat.shape[0] == 0:
        return []
    q = np.asarray(query_vec, dtype="<f4").reshape(-1)
    q = q / np.linalg.norm(q)
    m = mat / np.linalg.norm(mat, axis=1, keepdims=True)
    sims = m @ q
    order = np.argsort(-sims)[:limit]
    return [(ids[int(i)], float(1.0 - sims[int(i)])) for i in order]


def _bm25_candidates(conn, query, *, fts_tokenizer, limit, category=None, author=None, doc_id=None):
    fts_q = safe_fts_query(query, fts_tokenizer=fts_tokenizer)
    if not fts_q:
        return []
    filter_clauses, filter_params = _metadata_filter_sql(category=category, author=author, doc_id=doc_id)
    where = ["chunks_fts MATCH ?", *filter_clauses]
    sql = f"""
        SELECT {_CANDIDATE_COLUMNS}, bm25(chunks_fts, 1.0, 0.5, 0.5) AS bm25_score
        FROM chunks_fts
        JOIN chunks c ON c.id = chunks_fts.rowid
        JOIN documents d ON d.id = c.document_id
        WHERE {' AND '.join(where)}
        ORDER BY bm25_score ASC
        LIMIT ?
    """
    rows = conn.execute(sql, [fts_q, *filter_params, limit]).fetchall()
    return [(r, float(r["bm25_score"])) for r in rows]


def _vector_candidates(conn, query_vec, *, limit, category=None, author=None, doc_id=None):
    allowed: list[int] | None = None
    filter_clauses, filter_params = _metadata_filter_sql(category=category, author=author, doc_id=doc_id)
    if filter_clauses:
        where = " WHERE " + " AND ".join(filter_clauses)
        rows = conn.execute(
            f"SELECT c.id AS chunk_id FROM documents d JOIN chunks c ON c.document_id = d.id{where}",
            filter_params,
        ).fetchall()
        allowed = [int(r["chunk_id"]) for r in rows]
        if not allowed:
            return []
    mat, ids = _load_vectors(conn, allowed)
    top = _cosine_topk(mat, ids, query_vec, limit)
    results = []
    for cid, dist in top:
        row = conn.execute(
            f"SELECT {_CANDIDATE_COLUMNS} FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.id = ?",
            (cid,),
        ).fetchone()
        if row is not None:
            results.append((row, dist))
    return results


def _cosine_distances(conn, query_vec, chunk_ids: list[int]):
    if not chunk_ids:
        return {}
    mat, ids = _load_vectors(conn, chunk_ids)
    if mat.shape[0] == 0:
        return {}
    q = np.asarray(query_vec, dtype="<f4").reshape(-1)
    q = q / np.linalg.norm(q)
    m = mat / np.linalg.norm(mat, axis=1, keepdims=True)
    sims = m @ q
    return {ids[i]: float(1.0 - sims[i]) for i in range(len(ids))}


def fuse_hybrid_results(*, vec_hits, bm25_hits, cos_map, rrf_k, top_k):
    by_id: dict[int, sqlite3.Row] = {}
    rrf_scores: dict[int, float] = {}
    bm25_map: dict[int, float] = {}

    for rank, (row, _dist) in enumerate(vec_hits, start=1):
        cid = int(row["chunk_id"])
        by_id[cid] = row
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
    for rank, (row, bm25_val) in enumerate(bm25_hits, start=1):
        cid = int(row["chunk_id"])
        by_id[cid] = row
        bm25_map[cid] = bm25_val
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

    ranked = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)
    return [
        _row_to_result(by_id[cid], score=score, cosine_distance=cos_map.get(cid), bm25_score=bm25_map.get(cid))
        for cid, score in ranked[:top_k]
    ]


def execute_search(
    conn: sqlite3.Connection,
    query: str,
    *,
    expected_dims: int,
    fts_tokenizer: str,
    query_vector: np.ndarray | None = None,
    top_k: int = 5,
    mode: str = "hybrid",
    category: str | None = None,
    author: str | None = None,
    doc_id: str | None = None,
    rrf_k: int = 60,
) -> SearchResponse:
    require_positive_int(top_k, "top_k", max_value=MAX_TOP_K)
    require_positive_int(rrf_k, "rrf_k")
    if len(query) > MAX_QUERY_CHARS:
        raise ValueError(f"query exceeds maximum length of {MAX_QUERY_CHARS} characters")

    normalized_mode = mode.strip().lower()
    if normalized_mode not in SEARCH_MODES:
        raise ValueError(f"unknown search mode: {mode!r}")

    validated_qvec: np.ndarray | None = None
    if normalized_mode in VECTOR_MODES:
        if query_vector is None:
            raise ValueError(f"query_vector is required for mode={normalized_mode!r}")
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if q.ndim != 1 or (expected_dims > 0 and q.shape[0] != expected_dims):
            raise ValueError(f"query_vector dimension mismatch: expected ({expected_dims},), got {q.shape}")
        if not np.all(np.isfinite(q)) or float(np.linalg.norm(q)) == 0.0:
            raise ValueError("query_vector must be finite with non-zero norm")
        validated_qvec = q

    candidate_limit = min(max(top_k * 4, 20), MAX_TOP_K)
    vec_hits = (
        _vector_candidates(conn, validated_qvec, limit=candidate_limit, category=category, author=author, doc_id=doc_id)
        if validated_qvec is not None
        else []
    )
    bm25_hits = (
        _bm25_candidates(conn, query, fts_tokenizer=fts_tokenizer, limit=candidate_limit, category=category, author=author, doc_id=doc_id)
        if normalized_mode in {"bm25", "hybrid"}
        else []
    )

    cos_map: dict[int, float] = {int(r["chunk_id"]): dist for r, dist in vec_hits}
    if normalized_mode == "hybrid" and validated_qvec is not None and bm25_hits:
        missing = [int(r["chunk_id"]) for r, _ in bm25_hits if int(r["chunk_id"]) not in cos_map]
        if missing:
            cos_map.update(_cosine_distances(conn, validated_qvec, missing))

    best_cosine_distance = min(cos_map.values()) if cos_map else None

    if normalized_mode == "vector":
        results = [_row_to_result(r, score=1.0 - dist, cosine_distance=dist, bm25_score=None) for r, dist in vec_hits[:top_k]]
    elif normalized_mode == "bm25":
        results = [_row_to_result(r, score=-bm25_val, cosine_distance=None, bm25_score=bm25_val) for r, bm25_val in bm25_hits[:top_k]]
    else:
        results = fuse_hybrid_results(vec_hits=vec_hits, bm25_hits=bm25_hits, cos_map=cos_map, rrf_k=rrf_k, top_k=top_k)

    return SearchResponse(query=query, mode=normalized_mode, results=results, best_cosine_distance=best_cosine_distance)
