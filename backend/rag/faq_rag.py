from transformers import pipeline
from typing import Dict, List, Any
from .vector_store import VectorStore

generator = pipeline("text-generation", model="distilgpt2", max_new_tokens=200)
vector_store = VectorStore()

def build_prompt(query: str, contexts: List[Dict[str, Any]]) -> str:
    context_text = "\n".join([f"[{i+1}] {c['text']}" for i, c in enumerate(contexts)])
    prompt = (
        f"Context:\n{context_text}\n\n"
        f"Question: {query}\n"
        f"Answer the question based strictly on the context. "
        f"If answer not found, say 'I don't know'."
    )
    return prompt

def answer_question(query: str, top_k: int = 5) -> Dict[str, Any]:
    contexts = vector_store.query(query_text=query, top_k=top_k)
    prompt = build_prompt(query, contexts)
    result = generator(prompt)[0]["generated_text"]

    return {
        "question": query,
        "answer": result.strip(),
        "contexts": contexts
    }
