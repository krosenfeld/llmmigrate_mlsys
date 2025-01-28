
import os

from langchain_community.vectorstores import FAISS
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

from summary_utils import doc_loader, remove_special_tokens

import streamlit as st


def create_and_save_local(file_path, model_name):
    """
    Create embeddings from a document and save the FAISS index locally.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the embedding model to use.
    """
    # Extract the base name without extension for the index name
    name = os.path.splitext(os.path.basename(file_path))[0]
    
    # Initialize the embedding model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    
    # Load the document
    doc = doc_loader(file_path)
    
    # Split the document into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    
    # Process the split documents by removing special tokens
    processed_split_docs = remove_special_tokens(split_docs)
    
    # Create a FAISS index from the documents
    db = FAISS.from_documents(processed_split_docs, embeddings)
    
    # Save the FAISS index locally
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path, model_name):
    """
    Load a locally saved FAISS index.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the embedding model to use.

    Returns:
        FAISS: The loaded FAISS vector store.
    """
    # Extract the base name without extension for the index name
    name = os.path.splitext(os.path.basename(file_path))[0]
    
    # Initialize the embedding model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    
    # Load the FAISS index from the local folder
    db = FAISS.load_local(
        folder_path="local_embeddings", index_name=name, embeddings=embeddings
    )
    return db


def load_db_from_file_and_create_if_not_exists_local(file_path, model_name):
    """
    Load the FAISS index if it exists; otherwise, create and save it.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the embedding model to use.

    Returns:
        FAISS: The loaded or newly created FAISS vector store.
    """
    with st.spinner("Loading chat embeddings..."):
        try:
            # Attempt to load the existing FAISS index
            db = load_local_embeddings(file_path, model_name)
            print("success")
        except RuntimeError:
            # If loading fails, create and save a new FAISS index
            print("not found")
            create_and_save_local(file_path, model_name)
            db = load_local_embeddings(file_path, model_name)
    
    # Provide feedback to the user based on the loading result
    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    
    return db
