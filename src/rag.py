import os

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain
)

from langchain_classic.chains.retrieval import (
    create_retrieval_chain
)

from src.database import get_vector_store

from src.config import (
    TOP_K,
    GROQ_MODEL
)


load_dotenv()


def get_rag_chain(selected_documents):

    if not selected_documents:
        return None

    # =============================
    # Vector Database
    # =============================

    vector_store = get_vector_store()

    # =============================
    # Retriever
    # =============================

    retriever = vector_store.as_retriever(
        search_kwargs={
            "k": TOP_K,
            "filter": {
                "source": {
                    "$in": selected_documents
                }
            }
        }
    )

    # =============================
    # LLM
    # =============================

    llm = ChatGroq(
        model=GROQ_MODEL,
        temperature=0
    )

    # =============================
    # Prompt
    # =============================

    prompt = ChatPromptTemplate.from_template("""
You are a document-based AI assistant.

Answer ONLY using the provided context.

The user selected these documents:
{selected_documents}

Rules:

1. Use ONLY the provided context.
2. Do NOT use your own knowledge.
3. Do NOT invent information.
4. If the answer is not found in the context, say exactly:
"I don't know."

Context:
{context}

Question:
{input}
""")

    # =============================
    # Document Chain
    # =============================

    document_chain = create_stuff_documents_chain(
        llm,
        prompt
    )

    # =============================
    # Retrieval Chain
    # =============================

    retrieval_chain = create_retrieval_chain(
        retriever,
        document_chain
    )

    return retrieval_chain