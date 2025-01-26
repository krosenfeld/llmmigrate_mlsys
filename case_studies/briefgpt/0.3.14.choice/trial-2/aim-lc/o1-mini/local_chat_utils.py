
import os

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceInstructEmbeddings
from langchain_core.text_splitters import RecursiveCharacterTextSplitter

from summary_utils import doc_loader, remove_special_tokens

import streamlit as st


def create_and_save_local(file_path: str, model_name: str) -> None:
    """
    Create embeddings from a document and save them locally using FAISS.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the embedding model to use.
    """
    # Extract the base name of the file without extension
    name = os.path.splitext(os.path.basename(file_path))[0]
    
    # Initialize the embedding model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    
    # Load and process the document
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    
    # Separate texts and metadata for FAISS
    texts = [doc.page_content for doc in processed_split_docs]
    metadatas = [doc.metadata for doc in processed_split_docs]
    
    # Create the FAISS vector store from texts and embeddings
    db = FAISS.from_texts(texts, embeddings, metadatas=metadatas)
    
    # Save the FAISS index locally
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path: str, model_name: str) -> FAISS:
    """
    Load local FAISS embeddings from disk.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the embedding model to use.

    Returns:
        FAISS: The loaded FAISS vector store.
    """
    # Extract the base name of the file without extension
    name = os.path.splitext(os.path.basename(file_path))[0]
    
    # Initialize the embedding model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    
    # Load the FAISS index from local storage
    db = FAISS.load_local(folder_path="local_embeddings", index_name=name, embeddings=embeddings)
    
    return db


def load_db_from_file_and_create_if_not_exists_local(file_path: str, model_name: str) -> FAISS:
    """
    Load the FAISS vector store from a file. If it doesn't exist, create it and then load.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the embedding model to use.

    Returns:
        FAISS: The loaded or newly created FAISS vector store.
    """
    with st.spinner("Loading chat embeddings..."):
        try:
            # Attempt to load existing embeddings
            db = load_local_embeddings(file_path, model_name)
            st.write("Embeddings loaded successfully.")
        except (FileNotFoundError, RuntimeError) as e:
            st.write("Embeddings not found. Creating new embeddings...")
            # Create and save embeddings if loading fails
            create_and_save_local(file_path, model_name)
            db = load_local_embeddings(file_path, model_name)
    
    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    
    return db
