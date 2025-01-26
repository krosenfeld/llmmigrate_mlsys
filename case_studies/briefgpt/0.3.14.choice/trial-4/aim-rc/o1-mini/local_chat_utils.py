
import os

from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

from summary_utils import doc_loader, remove_special_tokens

import streamlit as st


def create_and_save_local(file_path: str, model_name: str) -> None:
    """
    Create embeddings from a document, split the document into chunks,
    process the chunks, and save the embeddings to a local FAISS index.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the HuggingFace model to use for embeddings.
    """
    # Extract the base name of the file without extension to use as the index name
    name = os.path.splitext(os.path.basename(file_path))[0]

    # Initialize the embedding model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)

    # Load the document
    doc = doc_loader(file_path)

    # Initialize the text splitter with desired chunk size and overlap
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

    # Split the document into chunks
    split_docs = splitter.split_documents(doc)

    # Process the split documents by removing special tokens
    processed_split_docs = remove_special_tokens(split_docs)

    # Create a FAISS vector store from the processed documents and embeddings
    db = FAISS.from_documents(processed_split_docs, embeddings)

    # Save the FAISS index locally
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path: str, model_name: str) -> FAISS:
    """
    Load a local FAISS embeddings index.

    Args:
        file_path (str): Path to the document file (used to derive the index name).
        model_name (str): Name of the HuggingFace model to use for embeddings.

    Returns:
        FAISS: The loaded FAISS vector store.
    """
    # Extract the base name of the file without extension to use as the index name
    name = os.path.splitext(os.path.basename(file_path))[0]

    # Initialize the embedding model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)

    # Load the FAISS index from the local folder
    db = FAISS.load_local(
        folder_path="local_embeddings", index_name=name, embeddings=embeddings
    )
    return db


def load_db_from_file_and_create_if_not_exists_local(file_path: str, model_name: str) -> FAISS:
    """
    Load a local FAISS embeddings index. If the index does not exist,
    create it from the provided document file.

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
            st.write("FAISS index loaded successfully.")
        except RuntimeError:
            # If loading fails (e.g., index does not exist), create and save a new index
            st.write("FAISS index not found. Creating a new one...")
            create_and_save_local(file_path, model_name)
            db = load_local_embeddings(file_path, model_name)

    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    
    return db
