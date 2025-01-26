Below is the original code refactored to work with langchain version 0.3.14. The core functionality, style, and structure remain the same. The main changes involve updating import statements to reflect current module paths in langchain.

--------------------------------------------------------------------------------
import os

import streamlit as st

# Updated imports for langchain 0.3.14
from langchain.vectorstores import FAISS
from langchain.embeddings.huggingface import HuggingFaceInstructEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

from summary_utils import doc_loader, remove_special_tokens


def create_and_save_local(file_path, model_name):
    """
    Loads documents from file_path, splits them, and creates a local FAISS index.
    """
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    doc = doc_loader(file_path)

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)

    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path, model_name):
    """
    Loads a local FAISS index from disk if it exists.
    """
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    db = FAISS.load_local(
        folder_path="local_embeddings",
        embeddings=embeddings,
        index_name=name
    )
    return db


def load_db_from_file_and_create_if_not_exists_local(file_path, model_name):
    """
    Attempts to load a local FAISS index, creating one if it doesn't exist.
    """
    with st.spinner("Loading chat embeddings..."):
        try:
            db = load_local_embeddings(file_path, model_name)
            print("FAISS index loaded successfully.")
        except RuntimeError:
            print("FAISS index not found, creating a new one...")
            create_and_save_local(file_path, model_name)
            db = load_local_embeddings(file_path, model_name)

    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    return db
--------------------------------------------------------------------------------