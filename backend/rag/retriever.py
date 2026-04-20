"""
MediCare AI — RAG Retriever
Retrieves relevant medical knowledge chunks from ChromaDB vector store.
"""

import logging
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

logger = logging.getLogger("rag.retriever")

CHROMA_DIR = Path(__file__).resolve().parent / "chroma_db"
COLLECTION_NAME = "medicare_medical_kb"


class MedicalRetriever:
    def __init__(self):
        if not CHROMA_DIR.exists():
            raise FileNotFoundError(
                f"Vector store not found at {CHROMA_DIR}. "
                "Run: python -m backend.rag.build_vectorstore"
            )

        self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = self.client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=self.ef,
        )
        logger.info(
            f"Retriever loaded: {self.collection.count()} chunks in store"
        )

    def retrieve(self, query: str, n_results: int = 5) -> list[dict]:
        """Retrieve the top-N most relevant knowledge chunks for a query."""
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results,
        )

        chunks = []
        for i in range(len(results["ids"][0])):
            chunks.append({
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i] if results.get("distances") else None,
            })

        return chunks

    def get_context(self, query: str, n_results: int = 5) -> str:
        """Retrieve and format context as a single string for the LLM."""
        chunks = self.retrieve(query, n_results)
        if not chunks:
            return ""

        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            source = chunk["metadata"].get("doc_title", "Unknown")
            context_parts.append(
                f"--- Source {i}: {source} ---\n{chunk['text']}"
            )

        return "\n\n".join(context_parts)
