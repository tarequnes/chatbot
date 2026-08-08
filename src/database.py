from langchain_chroma import Chroma

from src.config import VECTOR_DB_PATH
from src.embeddings import get_embeddings


def get_vector_store():

    embeddings = get_embeddings()

    return Chroma(
        persist_directory=VECTOR_DB_PATH,
        embedding_function=embeddings
    )


def delete_document(document_name):

    vector_store = get_vector_store()

    vector_store.delete(
        where={
            "source": document_name
        }
    )