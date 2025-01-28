
import os

from langchain_community.vectorstores.faiss import FAISS
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain.text_splitters import RecursiveCharacterTextSplitter

from summary_utils import doc_loader, remove_special_tokens

import streamlit as st


def create_and_save_local(file_path: str, model_name: str) -> None:
    """
    Create embeddings from a document, split the text, process it, and save the FAISS index locally.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the HuggingFace model to use for embeddings.
    """
    # Extract the base name without extension for the index name
    name = os.path.splitext(os.path.basename(file_path))[0]

    # Initialize the embeddings using HuggingFace model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)

    # Load the document
    doc = doc_loader(file_path)

    # Initialize the text splitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

    # Split the document into chunks
    split_docs = splitter.split_documents(doc)

    # Remove any special tokens from the split documents
    processed_split_docs = remove_special_tokens(split_docs)

    # Create the FAISS index from the processed documents and embeddings
    db = FAISS.from_documents(processed_split_docs, embeddings)

    # Save the FAISS index locally
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(folder_path: str, index_name: str, model_name: str) -> FAISS:
    """
    Load a local FAISS index from the specified folder.

    Args:
        folder_path (str): Path to the folder containing the FAISS index.
        index_name (str): Name of the FAISS index file (without extension).
        model_name (str): Name of the HuggingFace model to use for embeddings.

    Returns:
        FAISS: The loaded FAISS vector store.
    """
    # Initialize the embeddings using HuggingFace model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)

    # Load the FAISS index from the local folder
    db = FAISS.load_local(
        folder_path=folder_path,
        index_name=index_name,
        embeddings=embeddings
    )

    return db


def load_db_from_file_and_create_if_not_exists_local(file_path: str, model_name: str) -> FAISS:
    """
    Load the FAISS vector store from a file. If it doesn't exist, create it.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the HuggingFace model to use for embeddings.

    Returns:
        FAISS: The loaded or newly created FAISS vector store.
    """
    # Extract the base name without extension for the index name
    index_name = os.path.splitext(os.path.basename(file_path))[0]

    with st.spinner("Loading chat embeddings..."):
        try:
            # Attempt to load the existing FAISS index
            db = load_local_embeddings(folder_path="local_embeddings", index_name=index_name, model_name=model_name)
            st.write("FAISS index loaded successfully.")
        except (RuntimeError, FileNotFoundError):
            st.write("FAISS index not found. Creating a new one...")
            # If loading fails, create and save a new FAISS index
            create_and_save_local(file_path, model_name)
            # Attempt to load the newly created FAISS index
            db = load_local_embeddings(folder_path="local_embeddings", index_name=index_name, model_name=model_name)

    # Provide feedback to the user
    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... Failed to load chat embeddings.")

    return db
