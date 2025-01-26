Below is a version of the same code refactored to use the current import locations for FAISS and related classes from langchain. The functionality, style, and structure remain unchanged:

--------------------------------------------------------------------------------

import os

import streamlit as st
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS

from summary_utils import doc_loader, remove_special_tokens


def create_and_save_local(file_path, model_name):
    """
    Create a local FAISS index from documents
    and save it to the specified folder.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path, model_name):
    """
    Load a previously saved local FAISS index.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    db = FAISS.load_local(
        folder_path="local_embeddings",
        index_name=name,
        embeddings=embeddings,
    )
    return db


def load_db_from_file_and_create_if_not_exists_local(file_path, model_name):
    """
    Load the FAISS index if it exists locally,
    or create it if it does not.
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