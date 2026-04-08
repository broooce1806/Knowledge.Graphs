"""
Vector store module for section-wise document chunking and Chroma caching.
"""

import os
import logging
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

logger = logging.getLogger(__name__)

def chunk_text(text: str, chunk_size: int = 1500, chunk_overlap: int = 200) -> list[str]:
    """
    Split text section-wise. Prioritizes splitting on double newlines (paragraphs),
    then single newlines, then spaces. This keeps meaning coherent.
    """
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n\n", "\n\n", "\n", ". ", " ", ""],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    return splitter.split_text(text)


# Initialize client globally to maintain single SQLite lock
_chroma_client = None

def get_chroma_client():
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path="/app/chroma_db")
    return _chroma_client

def store_chunks(text: str, doc_title: str, collection: str = "casestudy_docs") -> int:
    """
    Chunk the given text, compute embeddings, and store them in ChromaDB.
    """
    chunks = chunk_text(text)
    if not chunks:
        return 0

    from datetime import datetime, timezone
    metadatas = [
        {
            "doc_title": doc_title,
            "chunk_index": i,
            "total_chunks": len(chunks),
            "collection": collection,
            "loaded_at": datetime.now(timezone.utc).isoformat(),
        }
        for i in range(len(chunks))
    ]

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set.")

    logger.info("Initializing ChromaDB connection and OpenAI Embeddings...")
    
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small", 
        api_key=api_key
    )

    vectorstore = Chroma(
        client=get_chroma_client(),
        collection_name=collection,
        embedding_function=embeddings,
    )

    logger.info("Storing %d section-chunks for document %s", len(chunks), doc_title)
    vectorstore.add_texts(texts=chunks, metadatas=metadatas)

    return len(chunks)
