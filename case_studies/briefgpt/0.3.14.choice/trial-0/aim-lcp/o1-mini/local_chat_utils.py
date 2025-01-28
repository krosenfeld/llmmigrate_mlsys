
import os

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceInstructEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

from summary_utils import doc_loader, remove_special_tokens

import streamlit as st


def create_and_save_local(file_path: str, model_name: str) -> None:
    """
    Create embeddings from a document, split the document into chunks,
    remove special tokens, and save the embeddings locally using FAISS.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the HuggingFace model to use for embeddings.

    Raises:
        ImportError: If the required packages are not installed.
        ValueError: If there are issues with document processing.
    """
    # Extract the base name without extension for indexing
    name = os.path.splitext(os.path.basename(file_path))[0]

    # Initialize the embedding model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)

    # Load the document
    doc = doc_loader(file_path)

    # Initialize the text splitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

    # Split the document into chunks
    split_docs = splitter.split_documents(doc)

    # Process the split documents by removing special tokens
    processed_split_docs = remove_special_tokens(split_docs)

    # Create a FAISS vector store from the processed documents
    db = FAISS.from_documents(processed_split_docs, embeddings)

    # Save the FAISS index locally
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path: str, model_name: str) -> FAISS:
    """
    Load local FAISS embeddings from the specified folder.

    Args:
        file_path (str): Path to the document file (used to derive the index name).
        model_name (str): Name of the HuggingFace model to use for embeddings.

    Returns:
        FAISS: The loaded FAISS vector store.

    Raises:
        ImportError: If the required packages are not installed.
        RuntimeError: If the FAISS index cannot be loaded.
    """
    # Extract the base name without extension for indexing
    name = os.path.splitext(os.path.basename(file_path))[0]

    # Initialize the embedding model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)

    # Load the FAISS index from the local folder
    db = FAISS.load_local(
        folder_path="local_embeddings",
        index_name=name,
        embeddings=embeddings
    )

    return db


def load_db_from_file_and_create_if_not_exists_local(file_path: str, model_name: str) -> FAISS:
    """
    Load FAISS embeddings from a local file. If the embeddings do not exist,
    create them and then load.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the HuggingFace model to use for embeddings.

    Returns:
        FAISS: The loaded or newly created FAISS vector store.
    """
    with st.spinner("Loading chat embeddings..."):
        try:
            db = load_local_embeddings(file_path, model_name)
            st.write("✅ Embeddings loaded successfully.")
        except (RuntimeError, FileNotFoundError):
            st.write("🔍 Embeddings not found. Creating new embeddings...")
            create_and_save_local(file_path, model_name)
            db = load_local_embeddings(file_path, model_name)

    if db:
        st.success("🔓 Loaded successfully! Start a chat below.")
    else:
        st.warning("⚠️ Something went wrong... failed to load chat embeddings.")

    return db
