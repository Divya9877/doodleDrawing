import os

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "faiss_index")

print("🔄 Loading RAG model...")

# Load once
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

db = FAISS.load_local(
    DB_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

print("✅ RAG Model Loaded")


def query_rag(query):
    try:
        results = db.similarity_search(query, k=1)

        if results:
            return results[0].page_content.strip()
        else:
            return None   # ✅ FIXED

    except Exception as e:
        print("❌ RAG Error:", e)
        return Nne   # ✅ FIXED