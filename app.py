import os
import streamlit as st

from src.rag import get_rag_chain
from src.ingestion import ingest_document


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Knowledge Assistant",
    page_icon="📚",
    layout="wide"
)


# ============================================================
# CONFIG
# ============================================================

DATA_DIR = "./data"


# ============================================================
# FUNCTIONS
# ============================================================

def get_documents():

    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)

    return sorted([
        file
        for file in os.listdir(DATA_DIR)
        if file.lower().endswith(".pdf")
    ])


# ============================================================
# SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "selected_documents" not in st.session_state:
    st.session_state.selected_documents = []


# ============================================================
# HEADER
# ============================================================

st.title("📚 Knowledge Assistant")

st.caption(
    "Ask questions about your Scrum, React, Laravel "
    "and other documents."
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("📚 Documents")

    # --------------------------------------------------------
    # ADD PDF
    # --------------------------------------------------------

    st.subheader("➕ Add PDF")

    uploaded_file = st.file_uploader(
        "Upload a PDF",
        type=["pdf"],
        key="pdf_uploader"
    )

    if uploaded_file is not None:

        file_path = os.path.join(
            DATA_DIR,
            uploaded_file.name
        )

        # Check if already exists
        if os.path.exists(file_path):

            st.warning(
                "⚠️ This PDF already exists."
            )

        else:

            if st.button(
                "Add PDF",
                use_container_width=True
            ):

                try:

                    # ------------------------------------------------
                    # Save PDF
                    # ------------------------------------------------

                    with open(
                        file_path,
                        "wb"
                    ) as f:

                        f.write(
                            uploaded_file.getbuffer()
                        )

                    st.info(
                        "📄 PDF saved. Creating embeddings..."
                    )

                    # ------------------------------------------------
                    # Ingest PDF
                    # ------------------------------------------------

                    chunks_count = ingest_document(
                        file_path
                    )

                    st.success(
                        f"✅ {uploaded_file.name} added successfully!"
                    )

                    st.write(
                        f"Created {chunks_count} chunks."
                    )

                    # ------------------------------------------------
                    # Refresh
                    # ------------------------------------------------

                    st.rerun()

                except Exception as e:

                    st.error(
                        f"❌ Error while adding PDF: {e}"
                    )

    st.divider()

    # ========================================================
    # DOCUMENT SELECTION
    # ========================================================

    documents = get_documents()

    if not documents:

        st.warning(
            "No PDF documents found."
        )

    else:

        selected_documents = st.multiselect(
            "Choose documents to search",
            documents,
            default=st.session_state.selected_documents
        )

        st.session_state.selected_documents = selected_documents

    st.write(
        f"Selected: "
        f"{len(st.session_state.selected_documents)} document(s)"
    )

    st.divider()

    # ========================================================
    # CLEAR CHAT
    # ========================================================

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()


# ============================================================
# NO DOCUMENT SELECTED
# ============================================================

if not st.session_state.selected_documents:

    st.info(
        "👈 Select at least one document from the sidebar."
    )

    st.stop()


# ============================================================
# CHAT HISTORY
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )

        # ----------------------------------------------------
        # Sources
        # ----------------------------------------------------

        if message.get("sources"):

            with st.expander("📄 Sources"):

                for source in message["sources"]:

                    st.write(
                        f"- {source['file']} "
                        f"— Page {source['page']}"
                    )


# ============================================================
# CHAT INPUT
# ============================================================

query = st.chat_input(
    "Ask something about your documents..."
)


if query:

    # ========================================================
    # USER MESSAGE
    # ========================================================

    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    with st.chat_message("user"):

        st.markdown(query)


    # ========================================================
    # ASSISTANT
    # ========================================================

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:

                # ------------------------------------------------
                # Create RAG chain
                # ------------------------------------------------

                chain = get_rag_chain(
                    st.session_state.selected_documents
                )

                # ------------------------------------------------
                # Ask question
                # ------------------------------------------------

                response = chain.invoke({
                    "input": query,
                    "selected_documents": ", ".join(
                        st.session_state.selected_documents
                    )
                })

                answer = response["answer"]

                # ------------------------------------------------
                # Sources
                # ------------------------------------------------

                sources = []

                for doc in response.get(
                    "context",
                    []
                ):

                    source = doc.metadata.get(
                        "source",
                        "Unknown"
                    )

                    page = doc.metadata.get(
                        "page",
                        0
                    )

                    sources.append({
                        "file": source,
                        "page": page + 1
                    })

                # ------------------------------------------------
                # Remove duplicates
                # ------------------------------------------------

                unique_sources = []

                seen = set()

                for source in sources:

                    key = (
                        source["file"],
                        source["page"]
                    )

                    if key not in seen:

                        seen.add(key)

                        unique_sources.append(
                            source
                        )

                # ------------------------------------------------
                # Display answer
                # ------------------------------------------------

                st.markdown(answer)

                # ------------------------------------------------
                # Display sources
                # ------------------------------------------------

                if unique_sources:

                    with st.expander(
                        "📄 Sources"
                    ):

                        for source in unique_sources:

                            st.write(
                                f"- {source['file']} "
                                f"— Page {source['page']}"
                            )

                # ------------------------------------------------
                # Save assistant message
                # ------------------------------------------------

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": unique_sources
                })

            except Exception as e:

                error_message = (
                    f"❌ Error: {str(e)}"
                )

                st.error(
                    error_message
                )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message
                })