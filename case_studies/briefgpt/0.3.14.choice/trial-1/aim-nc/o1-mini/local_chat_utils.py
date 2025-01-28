
import os

from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

from summary_utils import doc_loader, remove_special_tokens

import streamlit as st


def create_and_save_local(file_path: str, model_name: str) -> None:
    """
    Creates a FAISS index from the given document and saves it locally.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the embedding model to use.
    """
    # Extract the base name without extension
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
    Loads a local FAISS index.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the embedding model to use.

    Returns:
        FAISS: The loaded FAISS vector store.
    """
    # Extract the base name without extension
    name = os.path.splitext(os.path.basename(file_path))[0]
    
    # Initialize embeddings
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    
    # Load the FAISS index from local storage
    db = FAISS.load_local(
        folder_path="local_embeddings", 
        index_name=name, 
        embeddings=embeddings
    )
    return db


def load_db_from_file_and_create_if_not_exists_local(file_path: str, model_name: str) -> FAISS:
    """
    Loads the FAISS index if it exists; otherwise, creates and saves it.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the embedding model to use.

    Returns:
        FAISS: The loaded or newly created FAISS vector store.
    """
    with st.spinner("Loading chat embeddings..."):
        try:
            db = load_local_embeddings(file_path, model_name)
            print("FAISS index loaded successfully.")
        except RuntimeError:
            print("FAISS index not found. Creating a new one.")
            create_and_save_local(file_path, model_name)
            db = load_local_embeddings(file_path, model_name)
    
    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    
    return db
