import os
from dotenv import load_dotenv

load_dotenv()

# =============================
# Embedding Model
# =============================

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# =============================
# Vector Database
# =============================

VECTOR_DB_PATH = "./vector_db"

# =============================
# RAG
# =============================

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 3

# =============================
# LLM
# =============================

GROQ_MODEL = "llama-3.3-70b-versatile"