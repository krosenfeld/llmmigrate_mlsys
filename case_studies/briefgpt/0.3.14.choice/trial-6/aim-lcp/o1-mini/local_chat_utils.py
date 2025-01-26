
import os

from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

from summary_utils import doc_loader, remove_special_tokens

import streamlit as st


def create_and_save_local(file_path: str, model_name: str) -> None:
    """
    Create embeddings from a document and save them locally using FAISS.

    Args:
        file_path (str): The path to the document file.
        model_name (str): The name of the HuggingFace model to use for embeddings.
    """
    # Extract the base name without the file extension to use as the index name
    name = os.path.splitext(os.path.basename(file_path))[0]
    
    # Initialize the embeddings model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    
    # Load the document from the file
    doc = doc_loader(file_path)
    
    # Initialize the text splitter with specified chunk size and overlap
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    
    # Split the document into smaller chunks
    split_docs = splitter.split_documents(doc)
    
    # Remove any special tokens from the split documents
    processed_split_docs = remove_special_tokens(split_docs)
    
    # Create a FAISS index from the processed documents and embeddings
    db = FAISS.from_documents(processed_split_docs, embeddings)
    
    # Save the FAISS index locally with the specified folder and index name
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path: str, model_name: str) -> FAISS:
    """
    Load a locally saved FAISS index.

    Args:
        file_path (str): The path to the document file used to create the index.
        model_name (str): The name of the HuggingFace model used for embeddings.

    Returns:
        FAISS: The loaded FAISS vector store.
    """
    # Extract the base name without the file extension to use as the index name
    name = os.path.splitext(os.path.basename(file_path))[0]
    
    # Initialize the embeddings model
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    
    # Load the FAISS index from the local folder using the specified index name and embeddings
    db = FAISS.load_local(
        folder_path="local_embeddings",
        index_name=name,
        embeddings=embeddings
    )
    return db


def load_db_from_file_and_create_if_not_exists_local(file_path: str, model_name: str) -> FAISS:
    """
    Load a FAISS index from a file. If the index does not exist, create it and then load.

    Args:
        file_path (str): The path to the document file.
        model_name (str): The name of the HuggingFace model to use for embeddings.

    Returns:
        FAISS: The loaded or newly created FAISS vector store.
    """
    with st.spinner("Loading chat embeddings..."):
        try:
            # Attempt to load the existing FAISS index
            db = load_local_embeddings(file_path, model_name)
            print("success")
        except RuntimeError:
            # If loading fails (e.g., index not found), create and save the index
            print("not found")
            create_and_save_local(file_path, model_name)
            # Attempt to load the index again after creation
            db = load_local_embeddings(file_path, model_name)
    
    # Provide user feedback based on whether the index was successfully loaded
    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    
    return db
