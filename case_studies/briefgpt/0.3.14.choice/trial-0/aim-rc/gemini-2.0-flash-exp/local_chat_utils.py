
import os
from typing import Any

import streamlit as st
from langchain_community.embeddings import HuggingFaceInstructEmbeddings
from langchain_community.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# Assuming doc_loader and remove_special_tokens are defined elsewhere
# and are compatible with langchain Documents
# For example:
def doc_loader(file_path: str) -> list[Document]:
    """Loads a document from a file path."""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        metadata = {"source": file_path}
        return [Document(page_content=text, metadata=metadata)]
    except Exception as e:
        print(f"Error loading document: {e}")
        return []


def remove_special_tokens(documents: list[Document]) -> list[Document]:
    """Removes special tokens from the document content."""
    def replace_special_chars(text: str) -> str:
        return text.replace("\n", " ").replace("\t", " ").replace("\r", " ").strip()
    
    for doc in documents:
        doc.page_content = replace_special_chars(doc.page_content)
    return documents


def create_and_save_local(file_path: str, model_name: str) -> None:
    """Creates embeddings, splits documents, and saves to local FAISS index."""
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    docs = doc_loader(file_path)
    if not docs:
        print(f"No documents loaded from {file_path}, skipping.")
        return
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(docs)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path: str, model_name: str) -> FAISS:
    """Loads embeddings from a local FAISS index."""
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    db = FAISS.load_local(
        folder_path="local_embeddings", index_name=name, embeddings=embeddings
    )
    return db


def load_db_from_file_and_create_if_not_exists_local(
    file_path: str, model_name: str
) -> Optional[FAISS]:
    """Loads embeddings from local or creates them if they don't exist."""
    with st.spinner("Loading chat embeddings..."):
        db = None
        try:
            db = load_local_embeddings(file_path, model_name)
            print("success")
        except Exception:
            print("not found")
            create_and_save_local(file_path, model_name)
            try:
                db = load_local_embeddings(file_path, model_name)
            except Exception as e:
                print(f"Failed to load after creation: {e}")

    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    return db

if __name__ == '__main__':
    # Example usage
    file_path = "example.txt"  # Replace with your file path
    model_name = "hkunlp/instructor-large"  # Replace with your model name

    # Create a dummy file for testing
    with open(file_path, "w") as f:
        f.write("This is a test document.\nIt has multiple lines.\n\nAnd some extra whitespace.")

    # Initialize Streamlit (only needed if you're using Streamlit)
    st.title("FAISS Embedding Loader")

    # Load the embeddings (or create if they don't exist)
    db = load_db_from_file_and_create_if_not_exists_local(file_path, model_name)

    if db:
        # Example of similarity search (only if the database was loaded)
        query = "test document"
        results = db.similarity_search(query, k=2)
        st.write("Search results:")
        for doc in results:
            st.write(f"Content: {doc.page_content}")
            st.write(f"Metadata: {doc.metadata}")


    # Clean up the dummy file
    os.remove(file_path)
