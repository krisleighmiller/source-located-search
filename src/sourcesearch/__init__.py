"""Sanitized read-side search foundation extracted from CorpusVault.

Contains only the non-AI, non-sqlite_vec read/query/provenance layer:
FTS5 (BM25) lexical search, vector search by example (NumPy brute force),
reciprocal-rank fusion, and source provenance / fingerprint helpers.

Derived from the MIT-licensed CorpusVault project (krisleighmiller/corpusvault).
Deliberately excluded here: FastEmbed embedding, retrieval evaluation and
calibration, and the Model Context Protocol server.
"""

from sourcesearch.store import SourceStore
from sourcesearch.retrieval import SearchResponse, SearchResult

__all__ = ["SourceStore", "SearchResponse", "SearchResult"]
__version__ = "0.1.0"
