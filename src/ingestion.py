from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.database import get_vector_store


def ingest_document(file_path: str):
    """
    Load a PDF, split it into chunks,
    and add the chunks to the Chroma vector database.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if file_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    print(f"Loading PDF: {file_path.name}")

    # Load PDF
    loader = PyPDFLoader(str(file_path))
    documents = loader.load()

    # Add source filename to metadata
    for document in documents:
        document.metadata["source"] = file_path.name

    print(f"Loaded {len(documents)} pages.")

    # Split documents
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(documents)

    print(f"Created {len(chunks)} chunks.")

    # Get existing Chroma database
    vector_store = get_vector_store()

    # Add documents
    vector_store.add_documents(chunks)

    print(f"✅ {file_path.name} added successfully.")

    return len(chunks)