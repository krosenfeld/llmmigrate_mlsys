Below is a refactored version using the current "langchain" imports and APIs for FAISS, HuggingFaceInstructEmbeddings, and RecursiveCharacterTextSplitter while preserving your original code’s functionality and structure:

--------------------------------------------------------------------------------

import os

import streamlit as st
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS

from summary_utils import doc_loader, remove_special_tokens


def create_and_save_local(file_path: str, model_name: str) -> None:
    """
    Given a file path and a HuggingFaceInstructEmbeddings model name:
      1) Load the file as a document.
      2) Split it into chunks.
      3) Clean up special tokens.
      4) Create a FAISS vector store from the chunks.
      5) Save the vector store locally.

    :param file_path: Path to the file to process.
    :param model_name: Name of the HuggingFace Instruct model to use for embeddings.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)

    # Load document
    doc = doc_loader(file_path)

    # Split document into smaller chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)

    # Remove special tokens
    processed_split_docs = remove_special_tokens(split_docs)

    # Create FAISS vector store from documents
    db = FAISS.from_documents(processed_split_docs, embeddings)

    # Save vector store locally
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path: str, model_name: str) -> FAISS:
    """
    Load a previously saved FAISS vector store from the local folder.

    :param file_path: Path to the file (used to derive the index_name).
    :param model_name: Name of the HuggingFace Instruct model used during creation.
    :return: FAISS vector store object.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)

    # Load FAISS vector store
    db = FAISS.load_local(
        folder_path="local_embeddings", index_name=name, embeddings=embeddings
    )
    return db


def load_db_from_file_and_create_if_not_exists_local(
    file_path: str, model_name: str
) -> FAISS:
    """
    Attempts to load a local FAISS vector store. If it doesn't exist, it will be created.

    :param file_path: Path to the file to process.
    :param model_name: The HuggingFace Instruct model name to use for embeddings.
    :return: The loaded (or newly created) FAISS vector store.
    """
    with st.spinner("Loading chat embeddings..."):
        try:
            db = load_local_embeddings(file_path, model_name)
            print("Successfully loaded local embeddings.")
        except RuntimeError:
            print("Embeddings not found. Creating a new local index...")
            create_and_save_local(file_path, model_name)
            db = load_local_embeddings(file_path, model_name)
    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    return db

--------------------------------------------------------------------------------

Explanation of Updates:
• Imports now pull FAISS from langchain.vectorstores.  
• Still use HuggingFaceInstructEmbeddings from langchain.embeddings.  
• RecursiveCharacterTextSplitter is imported from langchain.text_splitter.  
• The rest of the code (e.g., doc_loader, remove_special_tokens, the function signatures, local saving/loading workflow) remains unchanged to preserve style and functionality.