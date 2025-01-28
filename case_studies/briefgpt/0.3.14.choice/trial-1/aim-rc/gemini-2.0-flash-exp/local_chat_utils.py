
import os
from pathlib import Path
from typing import Any

import streamlit as st
from langchain_community.embeddings import HuggingFaceInstructEmbeddings
from langchain_community.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from summary_utils import doc_loader, remove_special_tokens


def create_and_save_local(file_path: str, model_name: str) -> None:
    """Creates embeddings for a document and saves them locally."""
    name = Path(file_path).stem
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path: str, model_name: str) -> FAISS:
    """Loads embeddings from a local FAISS index."""
    name = Path(file_path).stem
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    db = FAISS.load_local(
        folder_path="local_embeddings", index_name=name, embeddings=embeddings
    )
    return db


def load_db_from_file_and_create_if_not_exists_local(
    file_path: str, model_name: str
) -> FAISS | None:
    """Loads a FAISS index from a file, creating it if it doesn't exist."""
    with st.spinner("Loading chat embeddings..."):
        try:
            db = load_local_embeddings(file_path, model_name)
            print("success")
        except RuntimeError:
            print("not found")
            create_and_save_local(file_path, model_name)
            db = load_local_embeddings(file_path, model_name)
    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    return db


if __name__ == "__main__":
    # Example Usage
    test_file_path = "test.txt"  # Replace with your test file
    test_model_name = "hkunlp/instructor-xl"  # Replace with your model

    # Create a dummy test file
    with open(test_file_path, "w") as f:
        f.write("This is a test document.\nIt has multiple lines.")

    # Load or create the database
    db = load_db_from_file_and_create_if_not_exists_local(
        test_file_path, test_model_name
    )

    if db:
        # Perform a similarity search as a test
        query = "test document"
        results = db.similarity_search(query, k=2)
        print(f"\nSearch results for '{query}':")
        for doc in results:
            print(f"- {doc.page_content}")

        # Clean up the test file and embeddings directory
        os.remove(test_file_path)
        import shutil
        shutil.rmtree("local_embeddings")

