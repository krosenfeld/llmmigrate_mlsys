
import os

from langchain_community.vectorstores.faiss import FAISS
from langchain_community.embeddings.huggingface import HuggingFaceInstructEmbeddings
from langchain_community.text_splitters.recursive_character import RecursiveCharacterTextSplitter

from summary_utils import doc_loader, remove_special_tokens

import streamlit as st


def create_and_save_local(file_path: str, model_name: str) -> None:
    """
    Create embeddings from a document, split the text, process it, and save the FAISS index locally.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the HuggingFace model to use for embeddings.
    """
    # Extract the base name of the file without extension
    name = os.path.splitext(os.path.basename(file_path))[0]
    
    # Initialize the embeddings model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    
    # Load the document
    doc = doc_loader(file_path)
    
    # Initialize the text splitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    
    # Split the document into chunks
    split_docs = splitter.split_documents(doc)
    
    # Remove any special tokens from the split documents
    processed_split_docs = remove_special_tokens(split_docs)
    
    # Create a FAISS vector store from the processed documents
    db = FAISS.from_documents(processed_split_docs, embeddings)
    
    # Save the FAISS index locally
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path: str, model_name: str) -> FAISS:
    """
    Load a locally saved FAISS index.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the HuggingFace model to use for embeddings.

    Returns:
        FAISS: The loaded FAISS vector store.
    """
    # Extract the base name of the file without extension
    name = os.path.splitext(os.path.basename(file_path))[0]
    
    # Initialize the embeddings model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    
    # Load the FAISS index from the local folder
    db = FAISS.load_local(
        folder_path="local_embeddings", index_name=name, embeddings=embeddings
    )
    
    return db


def load_db_from_file_and_create_if_not_exists_local(file_path: str, model_name: str) -> FAISS:
    """
    Load a FAISS vector store from a local file. If it doesn't exist, create and save it.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the HuggingFace model to use for embeddings.

    Returns:
        FAISS: The loaded or newly created FAISS vector store.
    """
    with st.spinner("Loading chat embeddings..."):
        try:
            # Attempt to load existing embeddings
            db = load_local_embeddings(file_path, model_name)
            print("Embeddings loaded successfully.")
        except RuntimeError as e:
            # If loading fails, create and save new embeddings
            print(f"Embeddings not found. Creating new embeddings. Error: {e}")
            create_and_save_local(file_path, model_name)
            db = load_local_embeddings(file_path, model_name)
    
    # Provide user feedback based on the success of loading/saving
    if db:
        st.success("Embeddings loaded successfully! You can start chatting below.")
    else:
        st.warning("Failed to load embeddings. Please check the file and model configurations.")
    
    return db
