
import os
from typing import Any, List, Optional, Union

import streamlit as st
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore
from langchain_community.embeddings import HuggingFaceInstructEmbeddings
from langchain_community.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from summary_utils import doc_loader, remove_special_tokens


def create_and_save_local(file_path: str, model_name: str) -> None:
    """Creates and saves local embeddings for a given file path.

    Args:
        file_path: The path to the file for which embeddings are to be created.
        model_name: The name of the embedding model to use.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path: str, model_name: str) -> FAISS:
    """Loads local embeddings from a specified file path.

    Args:
        file_path: The path to the file from which embeddings are to be loaded.
        model_name: The name of the embedding model to use.

    Returns:
        FAISS: The loaded FAISS vector store.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    db = FAISS.load_local(
        folder_path="local_embeddings", index_name=name, embeddings=embeddings
    )
    return db


def load_db_from_file_and_create_if_not_exists_local(
    file_path: str, model_name: str
) -> Optional[FAISS]:
    """Loads a vector database from a local file, creating it if it doesn't exist.

    Args:
        file_path: The path to the file for which the database should be loaded.
        model_name: The name of the embedding model to use.

    Returns:
        Optional[FAISS]: The loaded FAISS vector store, or None if loading fails.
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
