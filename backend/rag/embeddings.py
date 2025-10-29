from sentence_transformers import SentenceTransformer
from typing import List
import logging

logger = logging.getLogger(__name__)

# load local model
_model = SentenceTransformer("all-MiniLM-L6-v2")

def embed_texts(texts: List[str]) -> List[List[float]]:
    """Generate embeddings for list of texts."""
    if not texts:
        return []
    embeddings = _model.encode(texts, show_progress_bar=False)
    return embeddings.tolist()

def embed_text(text: str) -> List[float]:
    """Generate embedding for a single text."""
    return embed_texts([text])[0]
