
import os

from langchain_community.vectorstores import FAISS
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from summary_utils import doc_loader, remove_special_tokens

import streamlit as st


def create_and_save_local(file_path: str, model_name: str) -> None:
    """
    Create embeddings from a document and save the FAISS index locally.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the HuggingFace model to use for embeddings.
    """
    name = os.path.splitext(os.path.basename(file_path))[0]
    
    # Initialize embeddings
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    
    # Load and process the document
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
    Load a locally saved FAISS index.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the HuggingFace model used for embeddings.

    Returns:
        FAISS: The loaded FAISS vector store.
    """
    name = os.path.splitext(os.path.basename(file_path))[0]
    
    # Initialize embeddings
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    
    # Load the FAISS index
    db = FAISS.load_local(
        folder_path="local_embeddings", index_name=name, embeddings=embeddings
    )
    
    return db


def load_db_from_file_and_create_if_not_exists_local(file_path: str, model_name: str) -> FAISS:
    """
    Load a FAISS index from a file. If it doesn't exist, create and save it locally.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the HuggingFace model to use for embeddings.

    Returns:
        FAISS: The loaded or newly created FAISS vector store.
    """
    with st.spinner("Loading chat embeddings..."):
        try:
            # Attempt to load the existing FAISS index
            db = load_local_embeddings(file_path, model_name)
            st.success("Loaded successfully! Start a chat below.")
        except RuntimeError:
            # If loading fails, create and save a new FAISS index
            st.warning("Embeddings not found. Creating new embeddings...")
            create_and_save_local(file_path, model_name)
            db = load_local_embeddings(file_path, model_name)
            st.success("Created and loaded embeddings successfully!")
    
    return db
