Below is a refactored version that uses the current module paths for FAISS, embeddings, and text splitters, preserving the original workflow, function signatures, and structure:

--------------------------------------------------------------------------------

import os

import streamlit as st
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain.text_splitters import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS

from summary_utils import doc_loader, remove_special_tokens


def create_and_save_local(file_path, model_name):
    """
    Creates a local FAISS vector store from the given file and saves it locally.

    :param file_path: Path to the file to be processed.
    :param model_name: The HuggingFace instruct embedding model name.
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
    Loads a pre-saved local FAISS vector store.

    :param file_path: Path to the file whose corresponding index is to be loaded.
    :param model_name: The HuggingFace instruct embedding model name.
    :return: The FAISS vector store object.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    db = FAISS.load_local(
        folder_path="local_embeddings",
        index_name=name,
        embeddings=embeddings,
        # If necessary, enable below:
        # allow_dangerous_deserialization=True
    )
    return db


def load_db_from_file_and_create_if_not_exists_local(file_path, model_name):
    """
    Attempts to load a local FAISS vector store; if not found, creates and saves one.

    :param file_path: Path to the file from which to load or create the vector store.
    :param model_name: The HuggingFace instruct embedding model name.
    :return: The FAISS vector store object.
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