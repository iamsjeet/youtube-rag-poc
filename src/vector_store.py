"""Persistent local vector store with durable revision invalidation and matrix cache.

Defaults to `sqlite_numpy` on Windows (where Windows Application Control blocks
ChromaDB's `rpds` DLL). Enforces model/dimension/task-config consistency, protects
against silent backend switches, tracks a monotonic SQLite `data_revision` counter
via transactional triggers so independent store instances never serve stale cached
vectors, and explicitly declares each backend's atomicity guarantee.
"""

from __future__ import annotations

import json
import math
import sqlite3
from abc import ABC, abstractmethod
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np

from src.exceptions import VectorStoreCompatibilityError, VectorStoreError

DEFAULT_COLLECTION_NAME = "tripzy_youtube_rag_pilot"
DEFAULT_DIM = 768
DEFAULT_BACKEND = "sqlite_numpy"
DEFAULT_TASK_CONFIG = "ge2_title_text_qa_v1"
DEFAULT_BUSY_TIMEOUT_MS = 5000
STORE_SCHEMA_VERSION = "2.1"
DATA_REVISION_KEY = "data_revision"
BACKEND_CONFIG_FILENAME = "vector_store_config.json"

SCALAR_META_KEYS = (
    "chunk_id",
    "video_id",
    "source_id",
    "video_url",
    "title",
    "channel_name",
    "language",
    "chunk_type",
    "evidence_type",
    "source_type",
    "source_file",
    "start_timestamp",
    "end_timestamp",
    "point_timestamp",
    "timestamp_available",
    "original_timestamp_raw",
    "source_segment_ids",
    "verification_status",
    "caption_origin",
    "track_type",
    "evidence_modality",
    "is_visual_evidence",
    "is_transcript_evidence",
    "content_hash",
    "chunk_schema_version",
    "embedding_config_version",
)


def _extract_scalar_metadata(chunk: dict[str, Any]) -> dict[str, str]:
    meta: dict[str, str] = {}
    for k in SCALAR_META_KEYS:
        v = chunk.get(k)
        if v is None:
            meta[k] = ""
        elif isinstance(v, bool):
            meta[k] = "true" if v else "false"
        elif isinstance(v, (list, dict)):
            meta[k] = json.dumps(v, ensure_ascii=False)
        else:
            meta[k] = str(v)
    return meta


def _validate_vectors(chunks: list[dict[str, Any]], vectors: list[list[float]], expected_dim: int) -> None:
    if len(chunks) != len(vectors):
        raise ValueError(f"Chunk/vector count mismatch: {len(chunks)} chunks vs {len(vectors)} vectors")
    for idx, vec in enumerate(vectors):
        if len(vec) != expected_dim:
            raise ValueError(f"Vector {idx} has dim {len(vec)}, expected {expected_dim}")
        for j, val in enumerate(vec):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"Vector {idx} contains invalid value at index {j}: {val!r}")


class VectorStore(ABC):
    """Abstract contract for persistent vector stores backing Tripzy Travel RAG."""

    backend_name: str
    storage_path: str
    collection_name: str
    expected_dim: int
    model_name: str
    task_config: str
    supports_atomic_source_replace: bool
    consistency_guarantee: str

    @abstractmethod
    def upsert_chunks(self, chunks: list[dict[str, Any]], vectors: list[list[float]]) -> int:
        """Insert or update chunks and aligned vectors."""

    @abstractmethod
    def delete_by_source(self, source_id: str) -> int:
        """Delete all chunks belonging to the given source_id."""

    @abstractmethod
    def replace_source_atomic(
        self,
        source_id: str,
        chunks: list[dict[str, Any]],
        vectors: list[list[float]],
        *,
        require_atomic: bool = False,
    ) -> dict[str, Any]:
        """Replace all chunks for a source_id.

        Callers that MUST have transactional atomicity should pass `require_atomic=True`
        (or check `supports_atomic_source_replace`).
        """

    @abstractmethod
    def list_chunk_ids_by_source(self, source_id: str) -> set[str]:
        """Return chunk IDs associated with source_id."""

    @abstractmethod
    def count(self) -> int:
        """Return total stored chunk count."""

    @abstractmethod
    def query(
        self,
        query_vector: list[float],
        top_k: int = 6,
        filters: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return top_k chunks ranked by cosine similarity."""

    @abstractmethod
    def all_vector_dims(self) -> list[int]:
        """Return stored vector dimension for every row."""

    @abstractmethod
    def health_check(self) -> dict[str, Any]:
        """Return backend integrity and compatibility status."""


class ChromaVectorStore(VectorStore):
    """Optional persistent ChromaDB vector store (non-transactional source replace)."""

    backend_name = "chromadb"
    supports_atomic_source_replace = False
    consistency_guarantee = "best_effort_non_transactional_upsert_then_delete"

    def __init__(
        self,
        storage_dir: Path,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        expected_dim: int = DEFAULT_DIM,
        model_name: str = "gemini-embedding-2",
        task_config: str = DEFAULT_TASK_CONFIG,
    ) -> None:
        import chromadb

        self.storage_path = str((storage_dir / "chroma").as_posix())
        (storage_dir / "chroma").mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.expected_dim = expected_dim
        self.model_name = model_name
        self.task_config = task_config
        self._client = chromadb.PersistentClient(path=str(storage_dir / "chroma"))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={
                "hnsw:space": "cosine",
                "embedding_model": model_name,
                "embedding_dim": expected_dim,
                "task_config": task_config,
            },
        )
        col_meta = self._collection.metadata or {}
        if col_meta.get("embedding_model") and col_meta["embedding_model"] != model_name:
            raise VectorStoreCompatibilityError(
                f"Incompatible embedding model: store has {col_meta['embedding_model']}, requested {model_name}"
            )
        if col_meta.get("embedding_dim") and int(col_meta["embedding_dim"]) != expected_dim:
            raise VectorStoreCompatibilityError(
                f"Incompatible embedding dim: store has {col_meta['embedding_dim']}, requested {expected_dim}"
            )
        if col_meta.get("task_config") and col_meta["task_config"] != task_config:
            raise VectorStoreCompatibilityError(
                f"Incompatible task_config: store has {col_meta['task_config']}, requested {task_config}"
            )

    def upsert_chunks(self, chunks: list[dict[str, Any]], vectors: list[list[float]]) -> int:
        _validate_vectors(chunks, vectors, self.expected_dim)
        if not chunks:
            return 0
        self._collection.upsert(
            ids=[c["chunk_id"] for c in chunks],
            embeddings=vectors,
            documents=[c["text"] for c in chunks],
            metadatas=[_extract_scalar_metadata(c) for c in chunks],
        )
        return len(chunks)

    def delete_by_source(self, source_id: str) -> int:
        existing = self._collection.get(where={"source_id": source_id})
        ids = existing.get("ids") or []
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)

    def replace_source_atomic(
        self,
        source_id: str,
        chunks: list[dict[str, Any]],
        vectors: list[list[float]],
        *,
        require_atomic: bool = False,
    ) -> dict[str, Any]:
        """Best-effort non-transactional replacement (upsert new, then delete stale IDs).

        Raises VectorStoreError when `require_atomic=True` so callers cannot mistakenly
        assume transactional atomicity on ChromaDB.
        """
        if require_atomic:
            raise VectorStoreError(
                "ChromaVectorStore does not support transactional atomic source replacement "
                f"(consistency_guarantee={self.consistency_guarantee}). "
                "Use SqliteNumpyVectorStore or explicitly pass require_atomic=False."
            )
        _validate_vectors(chunks, vectors, self.expected_dim)
        old_ids = self.list_chunk_ids_by_source(source_id)
        new_ids = {c["chunk_id"] for c in chunks}
        if chunks:
            self.upsert_chunks(chunks, vectors)
        stale_ids = sorted(old_ids - new_ids)
        if stale_ids:
            self._collection.delete(ids=stale_ids)
        return {
            "deleted": len(stale_ids),
            "upserted": len(chunks),
            "atomic": False,
            "consistency_guarantee": self.consistency_guarantee,
        }

    def list_chunk_ids_by_source(self, source_id: str) -> set[str]:
        existing = self._collection.get(where={"source_id": source_id})
        return set(existing.get("ids") or [])

    def count(self) -> int:
        return int(self._collection.count())

    def query(
        self,
        query_vector: list[float],
        top_k: int = 6,
        filters: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1 or top_k > 50:
            raise ValueError(f"top_k must be an int in 1..50, got {top_k!r}")
        if len(query_vector) != self.expected_dim:
            raise ValueError(f"Query vector dim {len(query_vector)} != expected {self.expected_dim}")
        q = np.asarray(query_vector, dtype=np.float32)
        if not np.all(np.isfinite(q)):
            raise ValueError("Query vector contains NaN or Inf values")
        clean_filters = {k: str(v) for k, v in (filters or {}).items() if v}
        where: dict[str, Any] | None = None
        if len(clean_filters) == 1:
            k, v = next(iter(clean_filters.items()))
            where = {k: v}
        elif len(clean_filters) > 1:
            where = {"$and": [{k: v} for k, v in clean_filters.items()]}

        total = self.count()
        if total == 0:
            return []
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_vector],
            "n_results": min(top_k, total),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        raw = self._collection.query(**kwargs)
        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        return [
            {
                "chunk_id": cid,
                "text": doc,
                "metadata": dict(meta or {}),
                "distance": round(float(dist), 4),
                "similarity": round(1.0 - float(dist), 4),
            }
            for cid, doc, meta, dist in zip(ids, docs, metas, dists)
        ]

    def all_vector_dims(self) -> list[int]:
        raw = self._collection.get(include=["embeddings"])
        embs = raw.get("embeddings")
        return [len(v) for v in embs] if embs is not None else []

    def health_check(self) -> dict[str, Any]:
        dims = sorted(set(self.all_vector_dims()))
        ok = all(d == self.expected_dim for d in dims)
        return {
            "status": "healthy" if ok else "degraded",
            "backend": self.backend_name,
            "supports_atomic_source_replace": self.supports_atomic_source_replace,
            "consistency_guarantee": self.consistency_guarantee,
            "collection_name": self.collection_name,
            "storage_path": self.storage_path,
            "row_count": self.count(),
            "dims": dims,
            "expected_dim": self.expected_dim,
            "model_name": self.model_name,
            "integrity_check": "not_applicable_chromadb",
        }


class _MatrixCache:
    """In-memory row-normalized float32 matrix keyed by durable SQLite data_revision."""

    __slots__ = ("data_revision", "row_count", "chunk_ids", "texts", "metadatas", "unit_matrix", "zero_mask")

    def __init__(
        self,
        data_revision: int,
        row_count: int,
        chunk_ids: list[str],
        texts: list[str],
        metadatas: list[dict[str, Any]],
        unit_matrix: np.ndarray,
        zero_mask: np.ndarray,
    ) -> None:
        self.data_revision = data_revision
        self.row_count = row_count
        self.chunk_ids = chunk_ids
        self.texts = texts
        self.metadatas = metadatas
        self.unit_matrix = unit_matrix
        self.zero_mask = zero_mask


class SqliteNumpyVectorStore(VectorStore):
    """Persistent SQLite + NumPy cosine-similarity vector store (default backend)."""

    backend_name = "sqlite_numpy"
    supports_atomic_source_replace = True
    consistency_guarantee = "sqlite_transaction_serializable_local"

    def __init__(
        self,
        storage_dir: Path,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        expected_dim: int = DEFAULT_DIM,
        model_name: str = "gemini-embedding-2",
        task_config: str = DEFAULT_TASK_CONFIG,
        read_only: bool = False,
        busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
    ) -> None:
        if isinstance(expected_dim, bool) or not isinstance(expected_dim, int) or expected_dim <= 0:
            raise ValueError(f"expected_dim must be a positive int, got {expected_dim!r}")
        if isinstance(busy_timeout_ms, bool) or not isinstance(busy_timeout_ms, int) or busy_timeout_ms < 0:
            raise ValueError(f"busy_timeout_ms must be an int >= 0, got {busy_timeout_ms!r}")

        self.db_path = storage_dir / f"{collection_name}.sqlite"
        self.storage_path = str(self.db_path.as_posix())
        self.collection_name = collection_name
        self.expected_dim = expected_dim
        self.model_name = model_name
        self.task_config = task_config
        self.read_only = read_only
        self.busy_timeout_ms = busy_timeout_ms
        self._cache: _MatrixCache | None = None

        if not read_only:
            storage_dir.mkdir(parents=True, exist_ok=True)
            self._init_db()
        self._verify_compatibility()

    def _connect(self) -> sqlite3.Connection:
        timeout_s = max(0.1, self.busy_timeout_ms / 1000.0)
        if self.read_only and self.db_path.exists():
            conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=timeout_s, isolation_level=None)
        else:
            conn = sqlite3.connect(str(self.db_path), timeout=timeout_s, isolation_level=None)
        conn.execute(f"PRAGMA busy_timeout={self.busy_timeout_ms}")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            try:
                conn.execute("PRAGMA journal_mode=WAL")
            except sqlite3.OperationalError:
                pass
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS chunks (
                        chunk_id TEXT PRIMARY KEY,
                        text TEXT NOT NULL,
                        metadata_json TEXT NOT NULL,
                        embedding_json TEXT NOT NULL,
                        embedding_dim INTEGER NOT NULL,
                        embedding_model TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS store_meta (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    )
                    """
                )
                for k, v in (
                    ("schema_version", STORE_SCHEMA_VERSION),
                    ("backend", self.backend_name),
                    ("collection_name", self.collection_name),
                    ("embedding_model", self.model_name),
                    ("embedding_dim", str(self.expected_dim)),
                    ("task_config", self.task_config),
                    (DATA_REVISION_KEY, "0"),
                ):
                    conn.execute(
                        "INSERT OR IGNORE INTO store_meta (key, value) VALUES (?, ?)",
                        (k, v),
                    )
                # Durable transactional triggers: ANY insert/update/delete (including from
                # another store instance or raw SQL connection) bumps data_revision atomically.
                for trg_name, event in (
                    ("chunks_ai_rev", "INSERT"),
                    ("chunks_au_rev", "UPDATE"),
                    ("chunks_ad_rev", "DELETE"),
                ):
                    conn.execute(
                        f"""
                        CREATE TRIGGER IF NOT EXISTS {trg_name}
                        AFTER {event} ON chunks
                        BEGIN
                            INSERT INTO store_meta (key, value)
                            VALUES ('{DATA_REVISION_KEY}', '1')
                            ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1;
                        END
                        """
                    )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def _verify_compatibility(self) -> None:
        if not self.db_path.exists():
            return
        with closing(self._connect()) as conn:
            has_chunks = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='chunks'").fetchone()
            if has_chunks:
                rows = conn.execute("SELECT DISTINCT embedding_dim, embedding_model FROM chunks").fetchall()
                for dim, model in rows:
                    if int(dim) != self.expected_dim:
                        raise VectorStoreCompatibilityError(
                            f"Incompatible embedding dim in {self.db_path.name}: found {dim}, expected {self.expected_dim}"
                        )
                    if str(model) != self.model_name:
                        raise VectorStoreCompatibilityError(
                            f"Incompatible embedding model in {self.db_path.name}: found {model}, expected {self.model_name}"
                        )
            has_meta = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='store_meta'"
            ).fetchone()
            if has_meta:
                meta = dict(conn.execute("SELECT key, value FROM store_meta").fetchall())
                if meta.get("embedding_model") and meta["embedding_model"] != self.model_name:
                    raise VectorStoreCompatibilityError(
                        f"Store metadata model mismatch: {meta['embedding_model']} != {self.model_name}"
                    )
                if meta.get("embedding_dim") and int(meta["embedding_dim"]) != self.expected_dim:
                    raise VectorStoreCompatibilityError(
                        f"Store metadata dim mismatch: {meta['embedding_dim']} != {self.expected_dim}"
                    )
                if meta.get("task_config") and meta["task_config"] != self.task_config:
                    raise VectorStoreCompatibilityError(
                        f"Store metadata task_config mismatch: {meta['task_config']} != {self.task_config}"
                    )

    @staticmethod
    def _read_revision_and_trigger_state(conn: sqlite3.Connection) -> int | None:
        """Return durable integer data_revision ONLY if store_meta key and triggers exist."""
        has_meta = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='store_meta'").fetchone()
        if not has_meta:
            return None
        trg_rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='trigger' AND name IN ('chunks_ai_rev','chunks_au_rev','chunks_ad_rev')"
        ).fetchall()
        if len(trg_rows) < 3:
            return None
        row = conn.execute("SELECT value FROM store_meta WHERE key = ?", (DATA_REVISION_KEY,)).fetchone()
        if row is None:
            return None
        try:
            return int(row[0])
        except (TypeError, ValueError):
            return None

    def invalidate_cache(self) -> None:
        self._cache = None

    def _get_or_build_cache(self) -> _MatrixCache | None:
        if not self.db_path.exists():
            return None
        # Read revision and (if needed) rows inside ONE deferred read snapshot so
        # the cached matrix always matches the exact revision observed.
        with closing(self._connect()) as conn:
            conn.execute("BEGIN")
            try:
                data_revision = self._read_revision_and_trigger_state(conn)
                if data_revision is not None and self._cache is not None and self._cache.data_revision == data_revision:
                    conn.execute("COMMIT")
                    return self._cache
                rows = conn.execute("SELECT chunk_id, text, metadata_json, embedding_json FROM chunks").fetchall()
                conn.execute("COMMIT")
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

        chunk_ids: list[str] = []
        texts: list[str] = []
        metadatas: list[dict[str, Any]] = []
        if not rows:
            empty_mat = np.zeros((0, self.expected_dim), dtype=np.float32)
            cache = _MatrixCache(
                data_revision if data_revision is not None else -1,
                0,
                [],
                [],
                [],
                empty_mat,
                np.zeros((0,), dtype=bool),
            )
            self._cache = cache if data_revision is not None else None
            return cache

        mat = np.empty((len(rows), self.expected_dim), dtype=np.float32)
        for i, (cid, text, meta_raw, emb_raw) in enumerate(rows):
            vec_list = json.loads(emb_raw)
            if len(vec_list) != self.expected_dim:
                raise VectorStoreCompatibilityError(
                    f"Stored vector {cid} has incompatible dim {len(vec_list)} != {self.expected_dim}"
                )
            arr = np.asarray(vec_list, dtype=np.float32)
            if not np.all(np.isfinite(arr)):
                raise VectorStoreError(f"Stored vector {cid} contains NaN or Inf values")
            mat[i] = arr
            chunk_ids.append(str(cid))
            texts.append(str(text))
            metadatas.append(json.loads(meta_raw))

        norms = np.linalg.norm(mat, axis=1)
        zero_mask = norms == 0.0
        safe_norms = np.where(zero_mask, 1.0, norms).astype(np.float32)
        unit_mat = mat / safe_norms[:, np.newaxis]
        cache = _MatrixCache(
            data_revision if data_revision is not None else -1,
            len(rows),
            chunk_ids,
            texts,
            metadatas,
            unit_mat,
            zero_mask,
        )
        # Never cache legacy un-revisioned DBs without triggers (guarantees zero stale reads)
        self._cache = cache if data_revision is not None else None
        return cache

    def current_data_revision(self) -> int | None:
        if not self.db_path.exists():
            return None
        with closing(self._connect()) as conn:
            return self._read_revision_and_trigger_state(conn)

    def upsert_chunks(self, chunks: list[dict[str, Any]], vectors: list[list[float]]) -> int:
        if self.read_only:
            raise RuntimeError("Cannot upsert into read-only vector store")
        _validate_vectors(chunks, vectors, self.expected_dim)
        if not chunks:
            return 0
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO chunks
                    (chunk_id, text, metadata_json, embedding_json, embedding_dim, embedding_model)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            ch["chunk_id"],
                            ch["text"],
                            json.dumps(_extract_scalar_metadata(ch), ensure_ascii=False),
                            json.dumps(vec),
                            self.expected_dim,
                            self.model_name,
                        )
                        for ch, vec in zip(chunks, vectors)
                    ],
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        self.invalidate_cache()
        return len(chunks)

    def delete_by_source(self, source_id: str) -> int:
        if self.read_only:
            raise RuntimeError("Cannot delete from read-only vector store")
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                to_delete: list[tuple[str]] = []
                for cid, meta_raw in conn.execute("SELECT chunk_id, metadata_json FROM chunks").fetchall():
                    meta = json.loads(meta_raw)
                    if meta.get("source_id") == source_id or meta.get("source_file") == source_id:
                        to_delete.append((cid,))
                if to_delete:
                    conn.executemany("DELETE FROM chunks WHERE chunk_id = ?", to_delete)
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        self.invalidate_cache()
        return len(to_delete)

    def replace_source_atomic(
        self,
        source_id: str,
        chunks: list[dict[str, Any]],
        vectors: list[list[float]],
        *,
        require_atomic: bool = False,
    ) -> dict[str, Any]:
        """Atomically delete stale rows for source_id and insert replacements in one transaction."""
        _ = require_atomic  # Always transactional on SQLite
        if self.read_only:
            raise RuntimeError("Cannot modify read-only vector store")
        _validate_vectors(chunks, vectors, self.expected_dim)
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                to_delete: list[tuple[str]] = []
                for cid, meta_raw in conn.execute("SELECT chunk_id, metadata_json FROM chunks").fetchall():
                    meta = json.loads(meta_raw)
                    if meta.get("source_id") == source_id or meta.get("source_file") == source_id:
                        to_delete.append((cid,))
                if to_delete:
                    conn.executemany("DELETE FROM chunks WHERE chunk_id = ?", to_delete)
                if chunks:
                    conn.executemany(
                        """
                        INSERT OR REPLACE INTO chunks
                        (chunk_id, text, metadata_json, embedding_json, embedding_dim, embedding_model)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (
                                ch["chunk_id"],
                                ch["text"],
                                json.dumps(_extract_scalar_metadata(ch), ensure_ascii=False),
                                json.dumps(vec),
                                self.expected_dim,
                                self.model_name,
                            )
                            for ch, vec in zip(chunks, vectors)
                        ],
                    )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        self.invalidate_cache()
        return {
            "deleted": len(to_delete),
            "upserted": len(chunks),
            "atomic": True,
            "consistency_guarantee": self.consistency_guarantee,
        }

    def list_chunk_ids_by_source(self, source_id: str) -> set[str]:
        if not self.db_path.exists():
            return set()
        found: set[str] = set()
        with closing(self._connect()) as conn:
            for cid, meta_raw in conn.execute("SELECT chunk_id, metadata_json FROM chunks").fetchall():
                meta = json.loads(meta_raw)
                if meta.get("source_id") == source_id or meta.get("source_file") == source_id:
                    found.add(cid)
        return found

    def count(self) -> int:
        if not self.db_path.exists():
            return 0
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
            return int(row[0]) if row else 0

    def query(
        self,
        query_vector: list[float],
        top_k: int = 6,
        filters: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1 or top_k > 50:
            raise ValueError(f"top_k must be an int in 1..50, got {top_k!r}")
        if len(query_vector) != self.expected_dim:
            raise ValueError(f"Query vector dim {len(query_vector)} != expected {self.expected_dim}")
        q = np.asarray(query_vector, dtype=np.float32)
        if not np.all(np.isfinite(q)):
            raise ValueError("Query vector contains NaN or Inf values")

        cache = self._get_or_build_cache()
        if cache is None or cache.row_count == 0:
            return []

        clean_filters = {k: str(v) for k, v in (filters or {}).items() if v}
        if clean_filters:
            indices = [
                i
                for i, meta in enumerate(cache.metadatas)
                if all(str(meta.get(k, "")) == v for k, v in clean_filters.items())
            ]
            if not indices:
                return []
        else:
            indices = list(range(cache.row_count))

        q_norm = float(np.linalg.norm(q))
        if q_norm == 0.0:
            sims = np.zeros(len(indices), dtype=np.float32)
        else:
            q_unit = q / q_norm
            sub_mat = cache.unit_matrix[indices] if clean_filters else cache.unit_matrix
            sims = sub_mat @ q_unit
            if clean_filters:
                sims = np.where(cache.zero_mask[indices], 0.0, sims)
            else:
                sims = np.where(cache.zero_mask, 0.0, sims)

        k = min(top_k, len(indices))
        if k == len(indices):
            order = np.argsort(-sims)
        else:
            part = np.argpartition(-sims, k)[:k]
            order = part[np.argsort(-sims[part])]

        results: list[dict[str, Any]] = []
        for pos in order:
            row_idx = indices[int(pos)]
            sim = float(sims[int(pos)])
            results.append(
                {
                    "chunk_id": cache.chunk_ids[row_idx],
                    "text": cache.texts[row_idx],
                    "metadata": dict(cache.metadatas[row_idx]),
                    "distance": round(1.0 - sim, 4),
                    "similarity": round(sim, 4),
                }
            )
        return results

    def all_vector_dims(self) -> list[int]:
        if not self.db_path.exists():
            return []
        with closing(self._connect()) as conn:
            return [int(r[0]) for r in conn.execute("SELECT embedding_dim FROM chunks").fetchall()]

    def all_chunk_ids(self) -> set[str]:
        if not self.db_path.exists():
            return set()
        with closing(self._connect()) as conn:
            return {str(r[0]) for r in conn.execute("SELECT chunk_id FROM chunks").fetchall()}

    def health_check(self) -> dict[str, Any]:
        """Run non-destructive SQLite integrity, schema, revision, count, model, and dim checks."""
        if not self.db_path.exists():
            return {
                "status": "missing",
                "backend": self.backend_name,
                "supports_atomic_source_replace": self.supports_atomic_source_replace,
                "consistency_guarantee": self.consistency_guarantee,
                "collection_name": self.collection_name,
                "storage_path": self.storage_path,
                "row_count": 0,
                "integrity_check": "file_missing",
            }
        with closing(
            sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=max(0.1, self.busy_timeout_ms / 1000.0))
        ) as conn:
            integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
            journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            row_count = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            models_dims = conn.execute("SELECT DISTINCT embedding_model, embedding_dim FROM chunks").fetchall()
            has_meta = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='store_meta'"
            ).fetchone()
            meta = dict(conn.execute("SELECT key, value FROM store_meta").fetchall()) if has_meta else {}
            data_rev = self._read_revision_and_trigger_state(conn)

        dims = sorted({int(d) for _, d in models_dims})
        models = sorted({str(m) for m, _ in models_dims})
        compatible = (
            integrity == "ok"
            and all(d == self.expected_dim for d in dims)
            and all(m == self.model_name for m in models)
            and (not meta.get("task_config") or meta["task_config"] == self.task_config)
        )
        return {
            "status": "healthy" if compatible else "degraded",
            "backend": self.backend_name,
            "supports_atomic_source_replace": self.supports_atomic_source_replace,
            "consistency_guarantee": self.consistency_guarantee,
            "collection_name": self.collection_name,
            "storage_path": self.storage_path,
            "size_bytes": self.db_path.stat().st_size,
            "journal_mode": str(journal_mode),
            "integrity_check": str(integrity),
            "data_revision": data_rev,
            "matrix_cache_enabled": data_rev is not None,
            "row_count": row_count,
            "models": models,
            "dims": dims,
            "expected_model": self.model_name,
            "expected_dim": self.expected_dim,
            "schema_version": meta.get("schema_version", "legacy_v1"),
            "task_config": meta.get("task_config", "legacy_unspecified"),
        }


def _detect_existing_backend(storage_dir: Path, collection_name: str) -> str | None:
    cfg_path = storage_dir / BACKEND_CONFIG_FILENAME
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        return cfg.get("backend")
    if (storage_dir / f"{collection_name}.sqlite").exists():
        return "sqlite_numpy"
    if (storage_dir / "chroma").is_dir() and any((storage_dir / "chroma").iterdir()):
        return "chromadb"
    return None


def open_vector_store(
    storage_dir: Path,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    expected_dim: int = DEFAULT_DIM,
    model_name: str = "gemini-embedding-2",
    prefer_backend: str = DEFAULT_BACKEND,
    allow_backend_switch: bool = False,
    read_only: bool = False,
    task_config: str = DEFAULT_TASK_CONFIG,
    busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
) -> VectorStore:
    """Open persistent vector store with backend-switch and model/dim/task safeguards."""
    existing_backend = _detect_existing_backend(storage_dir, collection_name)
    if existing_backend and existing_backend != prefer_backend and not allow_backend_switch:
        raise VectorStoreCompatibilityError(
            f"Refusing silent backend switch from existing '{existing_backend}' store to '{prefer_backend}'. "
            f"Use explicit migration/rebuild or keep prefer_backend='{existing_backend}'."
        )

    if prefer_backend == "chromadb":
        return ChromaVectorStore(
            storage_dir=storage_dir,
            collection_name=collection_name,
            expected_dim=expected_dim,
            model_name=model_name,
            task_config=task_config,
        )

    return SqliteNumpyVectorStore(
        storage_dir=storage_dir,
        collection_name=collection_name,
        expected_dim=expected_dim,
        model_name=model_name,
        task_config=task_config,
        read_only=read_only,
        busy_timeout_ms=busy_timeout_ms,
    )
