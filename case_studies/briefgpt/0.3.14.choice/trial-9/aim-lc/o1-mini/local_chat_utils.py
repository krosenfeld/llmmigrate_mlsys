
import os

from langchain_community.vectorstores import FAISS
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

from summary_utils import doc_loader, remove_special_tokens

import streamlit as st


def create_and_save_local(file_path: str, model_name: str) -> None:
    """
    Create FAISS embeddings from a document and save them locally.

    Args:
        file_path (str): Path to the input document file.
        model_name (str): Name of the embedding model to use.
    """
    # Extract the base name of the file without extension
    name = os.path.splitext(os.path.basename(file_path))[0]
    
    # Initialize the embedding model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    
    # Load and preprocess the document
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    
    # Create FAISS index from documents
    db = FAISS.from_documents(processed_split_docs, embeddings)
    
    # Save the FAISS index locally
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path: str, model_name: str) -> FAISS:
    """
    Load FAISS embeddings from a local directory.

    Args:
        file_path (str): Path to the input document file.
        model_name (str): Name of the embedding model to use.

    Returns:
        FAISS: Loaded FAISS vector store.
    """
    # Extract the base name of the file without extension
    name = os.path.splitext(os.path.basename(file_path))[0]
    
    # Initialize the embedding model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    
    # Load the FAISS index from the local directory
    db = FAISS.load_local(
        folder_path="local_embeddings", index_name=name, embeddings=embeddings
    )
    return db


def load_db_from_file_and_create_if_not_exists_local(file_path: str, model_name: str) -> FAISS:
    """
    Load FAISS embeddings from a file. If not found, create and save them locally.

    Args:
        file_path (str): Path to the input document file.
        model_name (str): Name of the embedding model to use.

    Returns:
        FAISS: Loaded or newly created FAISS vector store.
    """
    with st.spinner("Loading chat embeddings..."):
        try:
            # Attempt to load existing embeddings
            db = load_local_embeddings(file_path, model_name)
            print("Embeddings loaded successfully.")
        except (RuntimeError, FileNotFoundError):
            print("Embeddings not found. Creating new embeddings.")
            # Create and save embeddings if loading fails
            create_and_save_local(file_path, model_name)
            db = load_local_embeddings(file_path, model_name)
    
    # Provide user feedback based on loading outcome
    if db:
        st.success("Embeddings loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    
    return db
