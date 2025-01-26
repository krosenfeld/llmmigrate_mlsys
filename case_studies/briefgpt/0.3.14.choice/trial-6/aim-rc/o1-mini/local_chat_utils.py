
import os

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceInstructEmbeddings
from langchain_community.text_splitters import RecursiveCharacterTextSplitter

from summary_utils import doc_loader, remove_special_tokens

import streamlit as st


def create_and_save_local(file_path: str, model_name: str) -> None:
    """
    Create a FAISS vector store from a document and save it locally.

    Args:
        file_path (str): Path to the input document.
        model_name (str): Name of the HuggingFace model to use for embeddings.
    """
    # Extract the base name without extension for index naming
    name = os.path.splitext(os.path.basename(file_path))[0]

    # Initialize the embedding model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)

    # Load the document
    doc = doc_loader(file_path)

    # Split the document into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)

    # Remove special tokens from the split documents
    processed_split_docs = remove_special_tokens(split_docs)

    # Create a FAISS vector store from the processed documents
    db = FAISS.from_documents(processed_split_docs, embeddings)

    # Save the FAISS index locally
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path: str, model_name: str) -> FAISS:
    """
    Load a local FAISS vector store.

    Args:
        file_path (str): Path to the input document.
        model_name (str): Name of the HuggingFace model used for embeddings.

    Returns:
        FAISS: Loaded FAISS vector store.
    """
    # Extract the base name without extension for index naming
    name = os.path.splitext(os.path.basename(file_path))[0]

    # Initialize the embedding model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)

    # Load the FAISS index from local storage
    db = FAISS.load_local(
        folder_path="local_embeddings",
        index_name=name,
        embedding_function=embeddings
    )
    return db


def load_db_from_file_and_create_if_not_exists_local(file_path: str, model_name: str) -> FAISS:
    """
    Load a FAISS vector store from a file. If it doesn't exist, create and save it.

    Args:
        file_path (str): Path to the input document.
        model_name (str): Name of the HuggingFace model to use for embeddings.

    Returns:
        FAISS: Loaded or newly created FAISS vector store.
    """
    with st.spinner("Loading chat embeddings..."):
        try:
            # Attempt to load existing FAISS index
            db = load_local_embeddings(file_path, model_name)
            st.success("Successfully loaded local embeddings.")
        except (RuntimeError, FileNotFoundError):
            # If loading fails, create and save a new FAISS index
            st.warning("Local embeddings not found. Creating a new FAISS index...")
            create_and_save_local(file_path, model_name)
            db = load_local_embeddings(file_path, model_name)
            st.success("Created and loaded new embeddings successfully!")
    
    return db
