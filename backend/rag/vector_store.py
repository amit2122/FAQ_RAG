import os
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)

class VectorStore:
    def __init__(self, persist_dir: str = "./data/vectordb"):
        os.makedirs(persist_dir, exist_ok=True)
        self.client = chromadb.Client(Settings(
            chroma_db_impl="duckdb+parquet",
            persist_directory=persist_dir
        ))
        self.collection = self.client.get_or_create_collection("faq_kb")

    def upsert_documents(self, docs: List[Dict[str, Any]]):
        ids = [d["id"] for d in docs]
        texts = [d["text"] for d in docs]
        metadatas = [d.get("metadata", {}) for d in docs]
        logger.info(f"Upserting {len(docs)} documents into Chroma...")
        self.collection.add(ids=ids, documents=texts, metadatas=metadatas)

    def query(self, query_text: str, top_k: int = 5) -> List[Dict[str, Any]]:
        result = self.collection.query(query_texts=[query_text], n_results=top_k)
        docs = []
        for i, doc in enumerate(result["documents"][0]):
            docs.append({
                "text": doc,
                "metadata": result["metadatas"][0][i],
                "score": float(result["distances"][0][i]),
            })
        return docs
