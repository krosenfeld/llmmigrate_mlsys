
import os
import uuid

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceInstructEmbeddings
from langchain_community.text_splitter import RecursiveCharacterTextSplitter

from summary_utils import doc_loader, remove_special_tokens

import streamlit as st


def create_and_save_local(file_path: str, model_name: str) -> None:
    """
    Creates FAISS embeddings from a document and saves them locally.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the HuggingFace model to use for embeddings.
    """
    # Extract the base name of the file without extension
    name = os.path.splitext(os.path.basename(file_path))[0]
    
    # Initialize the embedding model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    
    # Load and split the document
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    
    # Process the split documents
    processed_split_docs = remove_special_tokens(split_docs)
    
    # Prepare texts, metadatas, and generate unique IDs
    texts = [doc.page_content for doc in processed_split_docs]
    metadatas = [doc.metadata for doc in processed_split_docs]
    ids = [str(uuid.uuid4()) for _ in texts]  # Generate unique IDs; replace if custom IDs exist
    
    # Create FAISS index from texts
    db = FAISS.from_texts(
        texts=texts,
        embedding=embeddings,
        metadatas=metadatas,
        ids=ids
    )
    
    # Save the FAISS index locally
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path: str, model_name: str) -> FAISS:
    """
    Loads FAISS embeddings from a local directory.

    Args:
        file_path (str): Path to the document file (used to derive index name).
        model_name (str): Name of the HuggingFace model used for embeddings.

    Returns:
        FAISS: The loaded FAISS vector store.
    """
    # Extract the base name of the file without extension
    name = os.path.splitext(os.path.basename(file_path))[0]
    
    # Initialize the embedding model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    
    # Load the FAISS index locally
    db = FAISS.load_local(
        folder_path="local_embeddings",
        index_name=name,
        embeddings=embeddings
    )
    
    return db


def load_db_from_file_and_create_if_not_exists_local(file_path: str, model_name: str) -> FAISS:
    """
    Loads FAISS embeddings from a local directory or creates them if not found.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the HuggingFace model to use for embeddings.

    Returns:
        FAISS: The loaded or newly created FAISS vector store.
    """
    with st.spinner("Loading chat embeddings..."):
        try:
            db = load_local_embeddings(file_path, model_name)
            st.write("FAISS index loaded successfully.")
        except (RuntimeError, FileNotFoundError):
            st.write("FAISS index not found. Creating a new one...")
            create_and_save_local(file_path, model_name)
            db = load_local_embeddings(file_path, model_name)
    
    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    
    return db
