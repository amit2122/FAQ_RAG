import json
import uuid
from .vector_store import VectorStore

def index_data(json_path: str = "./data/clinic_info.json"):
    with open(json_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    docs = []
    for item in records:
        text = item.get("text") or item.get("content") or str(item)
        docs.append({
            "id": str(uuid.uuid4()),
            "text": text,
            "metadata": item
        })

    store = VectorStore()
    store.upsert_documents(docs)
    print(f"✅ Indexed {len(docs)} records into Chroma vector DB.")

if __name__ == "__main__":
    index_data()
