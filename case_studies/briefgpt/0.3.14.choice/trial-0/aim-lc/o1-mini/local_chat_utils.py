
import os

from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

from summary_utils import doc_loader, remove_special_tokens

import streamlit as st


def create_and_save_local(file_path: str, model_name: str) -> None:
    """
    Create embeddings from a document, split the text, process it, and save the FAISS index locally.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the HuggingFace model to use for embeddings.
    """
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(folder_path: str, index_name: str, model_name: str) -> FAISS:
    """
    Load a local FAISS index using the specified folder and index name.

    Args:
        folder_path (str): Path to the folder containing the FAISS index.
        index_name (str): Name of the FAISS index file.
        model_name (str): Name of the HuggingFace model used for embeddings.

    Returns:
        FAISS: The loaded FAISS vector store.
    """
    name = os.path.splitext(os.path.basename(index_name))[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    db = FAISS.load_local(
        folder_path=folder_path, index_name=name, embeddings=embeddings
    )
    return db


def load_db_from_file_and_create_if_not_exists_local(file_path: str, model_name: str) -> FAISS:
    """
    Load a FAISS index from a file if it exists. If not, create and save a new index.

    Args:
        file_path (str): Path to the document file.
        model_name (str): Name of the HuggingFace model to use for embeddings.

    Returns:
        FAISS: The loaded or newly created FAISS vector store.
    """
    with st.spinner("Loading chat embeddings..."):
        try:
            db = load_local_embeddings(folder_path="local_embeddings", index_name=file_path, model_name=model_name)
            st.success("Loaded successfully! Start a chat below.")
        except (RuntimeError, FileNotFoundError):
            st.warning("Embeddings not found. Creating new embeddings...")
            create_and_save_local(file_path, model_name)
            db = load_local_embeddings(folder_path="local_embeddings", index_name=file_path, model_name=model_name)
            st.success("Embeddings created and loaded successfully!")
    return db
