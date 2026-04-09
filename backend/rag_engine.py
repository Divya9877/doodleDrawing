import os

# ✅ Updated imports (IMPORTANT)
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# -------------------------------
# 📁 Paths
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWLEDGE_PATH = os.path.join(BASE_DIR, "knowledge")
DB_PATH = os.path.join(BASE_DIR, "faiss_index")

# -------------------------------
# 🔨 Create Vector DB (RUN ONCE)
# -------------------------------
def create_vector_db():
    docs = []

    # Load all text files
    for file in os.listdir(KNOWLEDGE_PATH):
        if file.endswith(".txt"):
            file_path = os.path.join(KNOWLEDGE_PATH, file)
            loader = TextLoader(file_path, encoding="utf-8")
            docs.extend(loader.load())

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=30
    )
    split_docs = splitter.split_documents(docs)

    # Create embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    # Create FAISS DB
    db = FAISS.from_documents(split_docs, embeddings)

    # Save DB
    db.save_local(DB_PATH)

    print("✅ Vector DB created successfully!")

# -------------------------------
# 📦 Load DB
# -------------------------------
def load_db():
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    db = FAISS.load_local(
        DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    return db

# -------------------------------
# 🔍 Query Function
# -------------------------------
def query_rag(query):
    try:
        db = load_db()

        # Search best match
        results = db.similarity_search(query, k=1)

        if results:
            return results[0].page_content.strip()
        else:
            return f"No information available for {query}"

    except Exception as e:
        print("❌ RAG Error:", e)
        return f"Error retrieving information for {query}"