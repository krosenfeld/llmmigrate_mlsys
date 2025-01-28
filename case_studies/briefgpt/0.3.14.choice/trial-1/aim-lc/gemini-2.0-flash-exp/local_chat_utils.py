
import os
from typing import Any

import streamlit as st
from langchain_community.embeddings import HuggingFaceInstructEmbeddings
from langchain_community.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from langchain_core.documents import Document

# Assuming doc_loader and remove_special_tokens are defined elsewhere
# For demonstration purposes, I'll provide dummy implementations:
def doc_loader(file_path: str) -> list[Document]:
    """Dummy document loader."""
    with open(file_path, "r") as f:
        text = f.read()
    return [Document(page_content=text)]

def remove_special_tokens(docs: list[Document]) -> list[Document]:
    """Dummy remove special tokens."""
    # This is a placeholder. Implement your token removal logic here.
    return docs


def create_and_save_local(file_path: str, model_name: str) -> None:
    """Creates embeddings from a file and saves them locally."""
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path: str, model_name: str) -> FAISS:
    """Loads embeddings from local storage."""
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    db = FAISS.load_local(
        folder_path="local_embeddings", index_name=name, embeddings=embeddings
    )
    return db


def load_db_from_file_and_create_if_not_exists_local(
    file_path: str, model_name: str
) -> Optional[FAISS]:
    """Loads embeddings from file or creates them if they don't exist."""
    with st.spinner("Loading chat embeddings..."):
        try:
            db = load_local_embeddings(file_path, model_name)
            print("success")
        except Exception:  # Catching a broader exception as FAISS might raise different errors
            print("not found")
            create_and_save_local(file_path, model_name)
            try:
                db = load_local_embeddings(file_path, model_name)
            except Exception as e:
                print(f"Failed to load embeddings after creation: {e}")
                db = None
        
    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    return db


if __name__ == "__main__":
    # Example usage
    file_path = "example.txt"
    model_name = "hkunlp/instructor-xl"

    # Create a dummy example.txt
    with open(file_path, "w") as f:
        f.write("This is a test document.\nIt has multiple lines.\nAnd some more text.")

    # Load the database
    db = load_db_from_file_and_create_if_not_exists_local(file_path, model_name)

    if db:
        # Example query
        query = "What is this document about?"
        results = db.similarity_search(query, k=2)
        print("\nSearch results:")
        for doc in results:
            print(f"- {doc.page_content}")
    
    # Clean up dummy file
    os.remove(file_path)
