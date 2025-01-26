
import os

from langchain_community.vectorstores.faiss import FAISS
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain_text_splitters.character import RecursiveCharacterTextSplitter

from summary_utils import doc_loader, remove_special_tokens

import streamlit as st


def create_and_save_local(file_path: str, model_name: str) -> None:
    """
    Creates a FAISS index from the provided file and saves it locally.

    Args:
        file_path (str): The path to the document to be indexed.
        model_name (str): The name of the HuggingFace model to use for embeddings.
    """
    # Extract the base name without extension to use as the index name
    name = os.path.splitext(os.path.basename(file_path))[0]

    # Initialize the embedding model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)

    # Load the document
    doc = doc_loader(file_path)

    # Initialize the text splitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

    # Split the document into chunks
    split_docs = splitter.split_documents(doc)

    # Process the document chunks by removing special tokens
    processed_split_docs = remove_special_tokens(split_docs)

    # Create the FAISS index from the processed documents
    db = FAISS.from_documents(processed_split_docs, embeddings)

    # Save the FAISS index locally
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path: str, model_name: str) -> FAISS:
    """
    Loads a local FAISS index from disk.

    Args:
        file_path (str): The path to the document whose index should be loaded.
        model_name (str): The name of the HuggingFace model used for embeddings.

    Returns:
        FAISS: The loaded FAISS vector store.
    """
    # Extract the base name without extension to use as the index name
    name = os.path.splitext(os.path.basename(file_path))[0]

    # Initialize the embedding model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)

    # Load the FAISS index from the specified local folder
    db = FAISS.load_local(
        folder_path="local_embeddings",
        index_name=name,
        embeddings=embeddings
    )

    return db


def load_db_from_file_and_create_if_not_exists_local(file_path: str, model_name: str) -> FAISS:
    """
    Loads a FAISS vector store from a local file. If the index does not exist,
    it creates and saves a new one.

    Args:
        file_path (str): The path to the document to be indexed or loaded.
        model_name (str): The name of the HuggingFace model to use for embeddings.

    Returns:
        FAISS: The loaded or newly created FAISS vector store.
    """
    with st.spinner("Loading chat embeddings..."):
        try:
            # Attempt to load the existing FAISS index
            db = load_local_embeddings(file_path, model_name)
            st.write("FAISS index loaded successfully.")
        except RuntimeError:
            # If loading fails (e.g., index does not exist), create and save a new one
            st.write("FAISS index not found. Creating a new index...")
            create_and_save_local(file_path, model_name)
            db = load_local_embeddings(file_path, model_name)

    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")

    return db
