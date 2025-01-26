Below is a refactored version of your code that aligns with the updated imports while preserving the same functionality, style, and structure as the original:

--------------------------------------------------------------------------------
import os

import streamlit as st

# Updated import for FAISS
from langchain_community.vectorstores import FAISS
# HuggingFaceInstructEmbeddings is still located in langchain.embeddings (no changes were introduced for it)
from langchain.embeddings import HuggingFaceInstructEmbeddings
# Updated import for RecursiveCharacterTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

from summary_utils import doc_loader, remove_special_tokens


def create_and_save_local(file_path, model_name):
    """Create FAISS vector store from a file and save locally."""
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path, model_name):
    """Load locally saved FAISS embeddings."""
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    db = FAISS.load_local(
        folder_path="local_embeddings", index_name=name, embeddings=embeddings
    )
    return db


def load_db_from_file_and_create_if_not_exists_local(file_path, model_name):
    """Load the vector store if it exists locally; otherwise, create it, then load."""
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
• FAISS is now imported from langchain_community.vectorstores instead of langchain.  
• RecursiveCharacterTextSplitter is now imported from langchain_text_splitters instead of langchain.text_splitter.  
• The rest of the code remains structurally unchanged and preserves the same logic and behavior.