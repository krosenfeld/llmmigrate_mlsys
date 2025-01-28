
import os

from langchain_community.vectorstores import FAISS
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain_community.text_splitter import RecursiveCharacterTextSplitter

from summary_utils import doc_loader, remove_special_tokens

import streamlit as st


def create_and_save_local(file_path, model_name):
    """Create FAISS index from documents and save it locally.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the embedding model.
    """
    # Extract the base name without extension for index naming
    name = os.path.splitext(os.path.basename(file_path))[0]

    # Initialize the embedding model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)

    # Load and process the document
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)

    # Extract texts and metadata from the documents
    texts = [doc.page_content for doc in processed_split_docs]
    metadatas = [doc.metadata for doc in processed_split_docs]

    # Create FAISS index from texts and embeddings
    db = FAISS.from_texts(texts=texts, embedding=embeddings, metadatas=metadatas)

    # Save the FAISS index locally
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path, model_name):
    """Load FAISS index from local storage.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the embedding model.

    Returns:
        FAISS: Loaded FAISS vector store.
    """
    # Extract the base name without extension for index naming
    name = os.path.splitext(os.path.basename(file_path))[0]

    # Initialize the embedding model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)

    # Load the FAISS index from local storage
    db = FAISS.load_local(
        folder_path="local_embeddings",
        index_name=name,
        embedding_function=embeddings
    )

    return db


def load_db_from_file_and_create_if_not_exists_local(file_path, model_name):
    """Load FAISS index if it exists; otherwise, create and load it.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the embedding model.

    Returns:
        FAISS: Loaded FAISS vector store.
    """
    with st.spinner("Loading chat embeddings..."):
        try:
            # Attempt to load existing FAISS index
            db = load_local_embeddings(file_path, model_name)
            print("FAISS index loaded successfully.")
        except (RuntimeError, FileNotFoundError, ValueError):
            # If loading fails, create and save a new FAISS index
            print("FAISS index not found. Creating a new index.")
            create_and_save_local(file_path, model_name)
            db = load_local_embeddings(file_path, model_name)

    # Provide user feedback based on the loading outcome
    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")

    return db
