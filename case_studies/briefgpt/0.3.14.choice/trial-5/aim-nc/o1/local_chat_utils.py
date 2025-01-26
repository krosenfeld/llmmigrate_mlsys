Below is a refactored version of your code that maintains the same functionality and structure, updated for langchain==0.3.14. The main differences include:  
• Importing FAISS from langchain.vectorstores instead of langchain  
• Adjusting calls to save_local and load_local so they use a folder path instead of the deprecated index_name parameter

--------------------------------------------------------------------------------

import os

import streamlit as st

# Updated import for FAISS
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

from summary_utils import doc_loader, remove_special_tokens


def create_and_save_local(file_path, model_name):
    """
    Load the given file, split it into chunks, remove special tokens,
    embed each chunk using HuggingFaceInstructEmbeddings, then store
    the embeddings in a local FAISS index.
    """
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)

    db = FAISS.from_documents(processed_split_docs, embeddings)
    # Save to local folder, using 'name' as a subdirectory
    db.save_local(os.path.join("local_embeddings", name))


def load_local_embeddings(file_path, model_name):
    """
    Load the local FAISS index corresponding to the given file and
    return the VectorStore instance for querying.
    """
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    # Load from the same subdirectory
    db = FAISS.load_local(os.path.join("local_embeddings", name), embeddings=embeddings)
    return db


def load_db_from_file_and_create_if_not_exists_local(file_path, model_name):
    """
    Attempt to load the local FAISS index. If it is not found, create it
    and then load it again.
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