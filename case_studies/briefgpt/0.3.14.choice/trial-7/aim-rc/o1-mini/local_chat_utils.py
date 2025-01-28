
import os

from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

from summary_utils import doc_loader, remove_special_tokens

import streamlit as st


def create_and_save_local(file_path: str, model_name: str) -> None:
    """
    Create FAISS embeddings from a document and save them locally.

    Args:
        file_path (str): Path to the document to be processed.
        model_name (str): Name of the HuggingFace model to use for embeddings.
    """
    # Extract the base name without extension for indexing
    name = os.path.splitext(os.path.basename(file_path))[0]

    # Initialize the embedding model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)

    # Load and preprocess the document
    documents = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(documents)
    processed_split_docs = remove_special_tokens(split_docs)

    # Create FAISS index from documents
    db = FAISS.from_documents(processed_split_docs, embeddings)

    # Save the FAISS index locally
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(folder_path: str, index_name: str, model_name: str) -> FAISS:
    """
    Load FAISS embeddings from a local directory.

    Args:
        folder_path (str): Directory where the FAISS index is saved.
        index_name (str): Name of the FAISS index file.
        model_name (str): Name of the HuggingFace model used for embeddings.

    Returns:
        FAISS: Loaded FAISS vector store.
    """
    # Initialize the embedding model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)

    # Load the FAISS index from the local directory
    db = FAISS.load_local(folder_path=folder_path, index_name=index_name, embeddings=embeddings)
    return db


def load_db_from_file_and_create_if_not_exists_local(file_path: str, model_name: str) -> FAISS:
    """
    Load FAISS embeddings from a file. If the embeddings do not exist, create and save them.

    Args:
        file_path (str): Path to the document to be processed.
        model_name (str): Name of the HuggingFace model to use for embeddings.

    Returns:
        FAISS: Loaded or newly created FAISS vector store.
    """
    # Extract the base name without extension for indexing
    name = os.path.splitext(os.path.basename(file_path))[0]

    with st.spinner("Loading chat embeddings..."):
        try:
            # Attempt to load existing embeddings
            db = load_local_embeddings(folder_path="local_embeddings", index_name=name, model_name=model_name)
            st.write("📂 Found existing embeddings and loaded successfully.")
        except (RuntimeError, FileNotFoundError):
            st.write("❌ Embeddings not found. Creating new embeddings...")
            # If loading fails, create and save new embeddings
            create_and_save_local(file_path, model_name)
            db = load_local_embeddings(folder_path="local_embeddings", index_name=name, model_name=model_name)
            st.write("✅ New embeddings created and loaded successfully.")

    # Provide user feedback based on the loading result
    if db:
        st.success("✅ Loaded successfully! Start a chat below.")
    else:
        st.warning("⚠️ Something went wrong... failed to load chat embeddings.")
    
    return db
