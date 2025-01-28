
import os

from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

from summary_utils import doc_loader, remove_special_tokens

import streamlit as st


def create_and_save_local(file_path, model_name):
    # Extract the base name without extension
    name = os.path.splitext(os.path.basename(file_path))[0]
    
    # Initialize embeddings
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    
    # Load and process the document
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    
    # Create FAISS vector store from documents
    db = FAISS.from_documents(processed_split_docs, embeddings)
    
    # Define the path to save the FAISS index
    save_path = os.path.join("local_embeddings", name)
    
    # Ensure the directory exists
    os.makedirs("local_embeddings", exist_ok=True)
    
    # Save the FAISS index locally
    db.save_local(save_path)


def load_local_embeddings(file_path, model_name):
    # Extract the base name without extension
    name = os.path.splitext(os.path.basename(file_path))[0]
    
    # Initialize embeddings
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    
    # Define the path where the FAISS index is saved
    load_path = os.path.join("local_embeddings", name)
    
    # Load the FAISS index from the local path
    db = FAISS.load_local(load_path, embeddings)
    
    return db


def load_db_from_file_and_create_if_not_exists_local(file_path, model_name):
    with st.spinner("Loading chat embeddings..."):
        try:
            # Attempt to load existing FAISS index
            db = load_local_embeddings(file_path, model_name)
            print("FAISS index loaded successfully.")
        except (RuntimeError, FileNotFoundError):
            print("FAISS index not found. Creating a new one.")
            # Create and save a new FAISS index if loading fails
            create_and_save_local(file_path, model_name)
            # Attempt to load the newly created FAISS index
            db = load_local_embeddings(file_path, model_name)
    
    # Provide feedback to the user
    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    
    return db
