Below is a refactored version of the code that uses and imports the classes and methods from the current langchain library APIs. The overall functionality and structure remain the same:

--------------------------------------------------------------------------------

import os

import streamlit as st
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter

from summary_utils import doc_loader, remove_special_tokens


def create_and_save_local(file_path: str, model_name: str) -> None:
    """
    Create local FAISS embeddings from a file and save them to disk.
    """
    # Determine a name for the local index from the file path
    name = os.path.split(file_path)[1].split(".")[0]

    # Initialize embeddings
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)

    # Load document(s) from file
    doc = doc_loader(file_path)

    # Prepare text splitter and split documents
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)

    # Apply any needed post-processing/cleaning (e.g. remove special tokens)
    processed_split_docs = remove_special_tokens(split_docs)

    # Generate and store FAISS index
    db = FAISS.from_documents(documents=processed_split_docs, embedding=embeddings)
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path: str, model_name: str) -> FAISS:
    """
    Load local FAISS embeddings for a specified file and embeddings model.
    """
    # Determine the local index name from the file path
    name = os.path.split(file_path)[1].split(".")[0]

    # Initialize embeddings
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)

    # Load existing FAISS index
    db = FAISS.load_local(folder_path="local_embeddings", index_name=name, embeddings=embeddings)
    return db


def load_db_from_file_and_create_if_not_exists_local(file_path: str, model_name: str) -> FAISS:
    """
    Convenience function to load embeddings index for a file if it exists,
    or create it and then load it if it does not.
    """
    with st.spinner("Loading chat embeddings..."):
        try:
            db = load_local_embeddings(file_path, model_name)
            print("success")
        except RuntimeError:
            print("not found")
            create_and_save_local(file_path, model_name)
            db = load_local_embeddings(file_path, model_name)

    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    return db

--------------------------------------------------------------------------------

Explanation of changes:
• Imports and class references are updated to the current langchain library locations (e.g., langchain.vectorstores.FAISS and langchain.text_splitter.RecursiveCharacterTextSplitter).  
• All existing logic, structure, and function signatures are maintained for compatibility.  
• Streamlit usage and custom utility functions (doc_loader, remove_special_tokens) remain unchanged.