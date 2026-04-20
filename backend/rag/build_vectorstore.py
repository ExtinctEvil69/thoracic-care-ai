"""
MediCare AI — Build ChromaDB vector store from medical knowledge base.
Run once (or after updating knowledge docs) to create/update the vector store.

Usage:
    python -m backend.rag.build_vectorstore
"""

import os
import re
import logging
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("rag.build")

KB_DIR = Path(__file__).resolve().parent / "knowledge_base"
CHROMA_DIR = Path(__file__).resolve().parent / "chroma_db"
COLLECTION_NAME = "medicare_medical_kb"


def chunk_markdown(text: str, max_chunk: int = 800) -> list[dict]:
    """Split markdown into semantic chunks by headings, respecting max size."""
    chunks = []
    # Split by ## headings first
    sections = re.split(r'\n(?=## )', text)

    for section in sections:
        section = section.strip()
        if not section:
            continue

        # Extract heading
        lines = section.split('\n')
        heading = lines[0].lstrip('#').strip() if lines[0].startswith('#') else ""
        body = '\n'.join(lines[1:]).strip() if len(lines) > 1 else section

        if not body:
            continue

        # If section is small enough, keep it whole
        if len(body) <= max_chunk:
            chunks.append({"heading": heading, "text": body})
        else:
            # Split by ### sub-headings
            subsections = re.split(r'\n(?=### )', body)
            for sub in subsections:
                sub = sub.strip()
                if not sub:
                    continue
                sub_lines = sub.split('\n')
                sub_heading = sub_lines[0].lstrip('#').strip() if sub_lines[0].startswith('#') else heading
                sub_body = '\n'.join(sub_lines[1:]).strip() if sub_lines[0].startswith('#') else sub

                if not sub_body:
                    continue

                # If still too large, split by paragraphs
                if len(sub_body) <= max_chunk:
                    chunks.append({"heading": sub_heading, "text": sub_body})
                else:
                    paragraphs = sub_body.split('\n\n')
                    current = ""
                    for para in paragraphs:
                        if len(current) + len(para) + 2 <= max_chunk:
                            current = current + '\n\n' + para if current else para
                        else:
                            if current:
                                chunks.append({"heading": sub_heading, "text": current})
                            current = para
                    if current:
                        chunks.append({"heading": sub_heading, "text": current})

    return chunks


def build():
    """Build the vector store from knowledge base markdown files."""
    logger.info("Building vector store from knowledge base...")

    # Gather all markdown files
    md_files = sorted(KB_DIR.glob("*.md"))
    if not md_files:
        logger.error(f"No markdown files found in {KB_DIR}")
        return

    logger.info(f"Found {len(md_files)} knowledge base files")

    # Chunk all documents
    all_chunks = []
    for md_file in md_files:
        text = md_file.read_text()
        # Extract top-level title
        title_match = re.match(r'^# (.+)', text)
        doc_title = title_match.group(1) if title_match else md_file.stem
        source = md_file.stem

        chunks = chunk_markdown(text)
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "id": f"{source}__{i}",
                "text": f"[{doc_title}] {chunk['heading']}\n\n{chunk['text']}",
                "metadata": {
                    "source": source,
                    "doc_title": doc_title,
                    "heading": chunk["heading"],
                    "chunk_index": i,
                },
            })

    logger.info(f"Created {len(all_chunks)} chunks from {len(md_files)} documents")

    # Create ChromaDB collection with sentence-transformer embeddings
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Delete existing collection if exists, then recreate
    try:
        client.delete_collection(COLLECTION_NAME)
        logger.info("Deleted existing collection")
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    # Add chunks in batches
    batch_size = 50
    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i:i + batch_size]
        collection.add(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[c["metadata"] for c in batch],
        )
        logger.info(f"  Added batch {i // batch_size + 1} ({len(batch)} chunks)")

    logger.info(f"Vector store built: {collection.count()} chunks in '{COLLECTION_NAME}'")
    logger.info(f"Stored at: {CHROMA_DIR}")


if __name__ == "__main__":
    build()
