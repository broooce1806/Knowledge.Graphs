import time
import os
import chromadb
from .vector_store import get_chroma_client
from langchain_openai import OpenAIEmbeddings

def query_vector_rag(question: str, collection_name: str = "casestudy_docs", top_k: int = 5) -> dict:
    """ Retrieves raw document chunks from ChromaDB. """
    start_time = time.time()
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return {"context": "", "chunks": [], "source": "vector_rag", "latency_ms": 0, "error": "No API key"}

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
    
    client = get_chroma_client()
    try:
        col = client.get_collection(collection_name)
    except Exception:
        return {"context": "", "chunks": [], "source": "vector_rag", "latency_ms": 0, "error": f"Collection {collection_name} not found"}
        
    try:
        query_vector = embeddings.embed_query(question)
        results = col.query(query_embeddings=[query_vector], n_results=top_k)
        chunks = results["documents"][0] if (results["documents"] and results["documents"][0]) else []
    except Exception as e:
        return {"context": "", "chunks": [], "source": "vector_rag", "latency_ms": 0, "error": str(e)}
    
    context = "\n\n".join(chunks)
    latency = (time.time() - start_time) * 1000
    
    return {
        "context": context,
        "chunks": chunks,
        "source": "vector_rag",
        "latency_ms": latency
    }
