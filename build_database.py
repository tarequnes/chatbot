import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from src.config import (
    EMBEDDING_MODEL,
    VECTOR_DB_PATH,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)


DATA_DIR = "./data"


print("=" * 50)
print("BUILDING VECTOR DATABASE")
print("=" * 50)


# =============================
# Find PDFs
# =============================

pdf_files = [
    file
    for file in os.listdir(DATA_DIR)
    if file.lower().endswith(".pdf")
]


if not pdf_files:

    print("❌ No PDF files found in data/")

    exit()


print(f"Found {len(pdf_files)} PDF(s).")


# =============================
# Load Documents
# =============================

all_documents = []


for file in pdf_files:

    file_path = os.path.join(
        DATA_DIR,
        file
    )

    print(f"\nLoading: {file}")

    loader = PyPDFLoader(file_path)

    documents = loader.load()

    # Important:
    # Store only filename as source

    for document in documents:
        document.metadata["source"] = file

    all_documents.extend(documents)

    print(f"Loaded {len(documents)} pages.")


print(
    f"\nTotal pages loaded: {len(all_documents)}"
)


# =============================
# Split Documents
# =============================

print("\nSplitting documents...")


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)


chunks = text_splitter.split_documents(
    all_documents
)


print(
    f"Created {len(chunks)} chunks."
)


# =============================
# Embeddings
# =============================

print("\nCreating embeddings...")


embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL
)


# =============================
# Vector Database
# =============================

print("\nBuilding Vector Database...")


Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=VECTOR_DB_PATH
)


print("\n✅ Vector Database created successfully!")

print("=" * 50)