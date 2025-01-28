
import os
from typing import Any

import streamlit as st
from langchain_community.embeddings import HuggingFaceInstructEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document


def doc_loader(file_path: str) -> list[Document]:
    """Loads a document from a file path."""
    loader = TextLoader(file_path)
    return loader.load()


def remove_special_tokens(documents: list[Document]) -> list[Document]:
    """Removes special tokens from a list of Documents."""
    for doc in documents:
        doc.page_content = doc.page_content.replace("\n", " ").replace("\t", " ")
    return documents


def create_and_save_local(file_path: str, model_name: str) -> None:
    """Creates embeddings from a file and saves them locally.

    Args:
        file_path: Path to the file to process.
        model_name: Name of the embedding model to use.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path: str, model_name: str) -> FAISS:
    """Loads embeddings from local storage.

    Args:
        file_path: Path to the file associated with the embeddings.
        model_name: Name of the embedding model to use.

    Returns:
        The loaded FAISS vector store.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    db = FAISS.load_local(
        folder_path="local_embeddings", index_name=name, embeddings=embeddings
    )
    return db


def load_db_from_file_and_create_if_not_exists_local(
    file_path: str, model_name: str
) -> FAISS | None:
    """Loads a vector store from a file or creates it if it doesn't exist.

    Args:
        file_path: Path to the file associated with the embeddings.
        model_name: Name of the embedding model to use.

    Returns:
        The loaded FAISS vector store, or None if loading fails.
    """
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
    # Example usage
    file_path = "example.txt"
    model_name = "hkunlp/instructor-xl"

    # Create a dummy example.txt
    with open(file_path, "w") as f:
        f.write("This is a test document.\nIt has multiple lines.")
    db = load_db_from_file_and_create_if_not_exists_local(file_path, model_name)
    if db:
        results = db.similarity_search("test", k=2)
        print(f"Search results: {results}")
    # Clean up
    os.remove(file_path)
    os.system("rm -rf local_embeddings")
