"""
Semantic memory with FAISS-first retrieval and a keyword fallback.
"""
from __future__ import annotations

import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from langchain_core.embeddings import Embeddings
    from langchain_community.vectorstores import FAISS
    FAISS_AVAILABLE = True
except ImportError:
    Embeddings = object  # type: ignore[assignment]
    FAISS_AVAILABLE = False

try:
    from langchain_chroma import Chroma
    from langchain_openai import OpenAIEmbeddings
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False


class LocalHashEmbeddings(Embeddings):
    """Deterministic local embeddings so FAISS can run without external APIs."""

    def __init__(self, dimension: int = 128) -> None:
        self.dimension = dimension

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)

    def _embed(self, text: str) -> List[float]:
        vector = [0.0] * self.dimension
        tokens = re.findall(r"[A-Za-z0-9_]+", text.lower())
        if not tokens:
            return vector

        for token in tokens:
            idx = hash(token) % self.dimension
            vector[idx] += 1.0

        norm = sum(value * value for value in vector) ** 0.5
        if norm:
            vector = [value / norm for value in vector]
        return vector


class _InMemoryVectorStore:
    """Naive in-memory fallback with keyword similarity."""

    def __init__(self) -> None:
        self._docs: List[Dict[str, Any]] = []

    def add(self, content: str, metadata: Dict[str, Any]) -> None:
        self._docs.append({"content": content, "metadata": metadata})

    def search(self, query: str, k: int = 4) -> List[Dict[str, Any]]:
        q_words = set(query.lower().split())
        scored = []
        for doc in self._docs:
            d_words = set(doc["content"].lower().split())
            score = len(q_words & d_words) / max(len(q_words), 1)
            scored.append((score, doc))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [doc for _, doc in scored[:k]]

    def clear(self) -> None:
        self._docs.clear()


class SemanticMemory:
    """
    FAISS-backed semantic memory with optional Chroma support and keyword fallback.

    Priority level: 4
    """

    PRIORITY = 4

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        collection_name: Optional[str] = None,
    ) -> None:
        self._backend = "keyword"
        self._faiss_store = None
        self._faiss_embeddings: Optional[LocalHashEmbeddings] = None
        self._faiss_dir = Path(persist_dir or os.getenv("FAISS_PERSIST_DIR", "./data/faiss"))
        self._faiss_dir.mkdir(parents=True, exist_ok=True)

        if FAISS_AVAILABLE:
            try:
                self._faiss_embeddings = LocalHashEmbeddings(
                    dimension=int(os.getenv("FAISS_EMBEDDING_DIM", "128"))
                )
                if self._has_faiss_index():
                    self._faiss_store = FAISS.load_local(
                        str(self._faiss_dir),
                        self._faiss_embeddings,
                        allow_dangerous_deserialization=True,
                    )
                self._backend = "faiss"
            except Exception as exc:
                print(f"[SemanticMemory] FAISS init failed ({exc}). Falling back.")

        if self._backend != "faiss" and CHROMA_AVAILABLE and os.getenv("OPENAI_API_KEY"):
            try:
                pdir = persist_dir or os.getenv("CHROMA_PERSIST_DIR", "./data/chroma")
                cname = collection_name or os.getenv("CHROMA_COLLECTION", "semantic_memory")
                embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
                self._store = Chroma(
                    collection_name=cname,
                    embedding_function=embeddings,
                    persist_directory=pdir,
                )
                self._backend = "chroma"
            except Exception as exc:
                print(f"[SemanticMemory] Chroma init failed ({exc}). Using keyword fallback.")
                self._store = _InMemoryVectorStore()
        elif self._backend != "faiss":
            print("[SemanticMemory] Using in-memory keyword-based fallback.")
            self._store = _InMemoryVectorStore()

    def add(
        self,
        content: str,
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        meta = dict(metadata or {})
        meta["session_id"] = session_id or "global"
        meta["timestamp"] = time.time()

        if self._backend == "faiss":
            if self._faiss_store is None:
                self._faiss_store = FAISS.from_texts(
                    [content],
                    self._faiss_embeddings,
                    metadatas=[meta],
                    ids=[str(uuid.uuid4())],
                )
            else:
                self._faiss_store.add_texts([content], metadatas=[meta], ids=[str(uuid.uuid4())])
            self._faiss_store.save_local(str(self._faiss_dir))
            return

        if self._backend == "chroma":
            self._store.add_texts(
                texts=[content],
                metadatas=[meta],
                ids=[str(uuid.uuid4())],
            )
            return

        self._store.add(content, meta)

    def search(self, query: str, k: int = 4, session_id: Optional[str] = None) -> List[str]:
        """Return top-k relevant snippets for the query."""
        if self._backend == "faiss":
            if self._faiss_store is None and self._has_faiss_index():
                self._faiss_store = FAISS.load_local(
                    str(self._faiss_dir),
                    self._faiss_embeddings,
                    allow_dangerous_deserialization=True,
                )
            if self._faiss_store is None:
                return []
            docs = self._faiss_store.similarity_search(query, k=max(k * 4, 8))
            filtered = [doc for doc in docs if self._session_matches(doc.metadata, session_id)]
            return [doc.page_content for doc in filtered[:k]]

        if self._backend == "chroma":
            docs = self._store.similarity_search(query, k=max(k * 4, 8))
            filtered = [doc for doc in docs if self._session_matches(doc.metadata, session_id)]
            return [doc.page_content for doc in filtered[:k]]

        results = self._store.search(query, k=max(k * 4, 8))
        filtered = [item for item in results if self._session_matches(item["metadata"], session_id)]
        return [item["content"] for item in filtered[:k]]

    def format_for_context(self, query: str, session_id: Optional[str] = None, k: int = 3) -> str:
        results = self.search(query, k=k, session_id=session_id)
        if not results:
            return ""
        lines = ["Relevant Knowledge:"]
        for idx, snippet in enumerate(results, 1):
            lines.append(f"  {idx}. {snippet}")
        return "\n".join(lines)

    def clear(self) -> None:
        if self._backend == "faiss":
            self._faiss_store = None
            if self._faiss_dir.exists():
                shutil.rmtree(self._faiss_dir)
            self._faiss_dir.mkdir(parents=True, exist_ok=True)
            return

        if self._backend == "chroma":
            self._store.delete_collection()
            return

        self._store.clear()

    def _session_matches(self, metadata: Dict[str, Any], session_id: Optional[str]) -> bool:
        if session_id is None:
            return True
        stored = metadata.get("session_id")
        return stored in {session_id, "global", None}

    def _has_faiss_index(self) -> bool:
        return (self._faiss_dir / "index.faiss").exists() and (self._faiss_dir / "index.pkl").exists()

    def __repr__(self) -> str:
        return f"SemanticMemory(backend={self._backend!r})"
