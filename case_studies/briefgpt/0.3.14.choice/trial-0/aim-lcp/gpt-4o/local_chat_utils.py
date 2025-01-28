
import os
import streamlit as st

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from summary_utils import doc_loader, remove_special_tokens


def create_and_save_local(file_path, model_name):
    """Create FAISS index from document and save locally."""
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = OpenAIEmbeddings(model=model_name)
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    
    # Create FAISS index from processed documents and embeddings
    db = FAISS.from_texts(processed_split_docs, embeddings)
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path, model_name):
    """Load FAISS index from local storage."""
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = OpenAIEmbeddings(model=model_name)
    
    # Load FAISS index using embeddings
    db = FAISS.load_local(
        folder_path="local_embeddings", index_name=name, embeddings=embeddings
    )
    return db


def load_db_from_file_and_create_if_not_exists_local(file_path, model_name):
    """Load FAISS index or create it if it doesn't exist."""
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
