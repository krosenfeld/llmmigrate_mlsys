
import os

from langchain_community.vectorstores import FAISS
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

from summary_utils import doc_loader, remove_special_tokens

import streamlit as st


def create_and_save_local(file_path: str, model_name: str) -> None:
    """
    Create a FAISS vector store from documents and save it locally.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the HuggingFace model to use for embeddings.
    """
    # Extract the base name without extension for the index name
    name = os.path.splitext(os.path.basename(file_path))[0]

    # Initialize the embedding model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)

    # Load and split the document
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)

    # Remove special tokens from the split documents
    processed_split_docs = remove_special_tokens(split_docs)

    # Extract texts, metadatas, and ids from the processed documents
    texts = [doc.page_content for doc in processed_split_docs]
    metadatas = [doc.metadata for doc in processed_split_docs]
    ids = [doc.id for doc in processed_split_docs] if hasattr(processed_split_docs[0], "id") else None

    # Generate embeddings for the texts
    text_embeddings = embeddings.embed_documents(texts)

    # Create the FAISS vector store using precomputed embeddings
    db = FAISS.from_embeddings(
        text_embeddings=zip(texts, text_embeddings),
        embedding=embeddings,
        metadatas=metadatas,
        ids=ids,
    )

    # Save the FAISS index locally
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path: str, model_name: str) -> FAISS:
    """
    Load a FAISS vector store from local storage.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the HuggingFace model to use for embeddings.

    Returns:
        FAISS: The loaded FAISS vector store.
    """
    # Extract the base name without extension for the index name
    name = os.path.splitext(os.path.basename(file_path))[0]

    # Initialize the embedding model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)

    # Load the FAISS vector store from local storage
    db = FAISS.load_local(
        folder_path="local_embeddings",
        index_name=name,
        embeddings=embeddings
    )
    return db


def load_db_from_file_and_create_if_not_exists_local(file_path: str, model_name: str) -> FAISS:
    """
    Load a FAISS vector store from local storage. If it doesn't exist, create and save it.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the HuggingFace model to use for embeddings.

    Returns:
        FAISS: The loaded or newly created FAISS vector store.
    """
    with st.spinner("Loading chat embeddings..."):
        try:
            db = load_local_embeddings(file_path, model_name)
            print("Embeddings loaded successfully.")
        except (RuntimeError, FileNotFoundError):
            print("Embeddings not found. Creating a new index.")
            create_and_save_local(file_path, model_name)
            db = load_local_embeddings(file_path, model_name)
    
    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    
    return db
