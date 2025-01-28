
import os
from pathlib import Path

import streamlit as st
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS

from summary_utils import doc_loader, remove_special_tokens


def create_and_save_local(file_path: str, model_name: str) -> None:
    """
    Create embeddings from a document, split the document into chunks,
    process the chunks, and save the embeddings locally using FAISS.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the HuggingFace model to use for embeddings.
    """
    # Extract the base name without extension for indexing
    name = Path(file_path).stem

    # Initialize the embedding model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)

    # Load the document
    doc = doc_loader(file_path)

    # Initialize the text splitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

    # Split the document into chunks
    split_docs = splitter.split_documents(doc)

    # Remove special tokens from the split documents
    processed_split_docs = remove_special_tokens(split_docs)

    # Create a FAISS vector store from the processed documents
    db = FAISS.from_documents(processed_split_docs, embeddings)

    # Save the FAISS index locally
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path: str, model_name: str) -> FAISS:
    """
    Load a local FAISS vector store based on the provided file path and model name.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the HuggingFace model to use for embeddings.

    Returns:
        FAISS: The loaded FAISS vector store.
    """
    # Extract the base name without extension for indexing
    name = Path(file_path).stem

    # Initialize the embedding model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)

    # Load the FAISS vector store from the local directory
    db = FAISS.load_local(folder_path="local_embeddings", index_name=name, embeddings=embeddings)

    return db


def load_db_from_file_and_create_if_not_exists_local(file_path: str, model_name: str) -> FAISS:
    """
    Load a local FAISS vector store if it exists. If not, create it by processing the file.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the HuggingFace model to use for embeddings.

    Returns:
        FAISS: The loaded or newly created FAISS vector store.
    """
    with st.spinner("Loading chat embeddings..."):
        try:
            db = load_local_embeddings(file_path, model_name)
            st.write("Embeddings loaded successfully.")
        except (FileNotFoundError, RuntimeError) as e:
            st.warning(f"Embeddings not found. Creating new embeddings. Error: {e}")
            create_and_save_local(file_path, model_name)
            db = load_local_embeddings(file_path, model_name)

    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    
    return db
