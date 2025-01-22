
import os
from typing import Any

import streamlit as st
from langchain_community.embeddings import HuggingFaceInstructEmbeddings
from langchain_community.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from langchain_community.document_loaders import TextLoader


def doc_loader(file_path: str) -> list[Document]:
    """Loads a document from a file path.

    Args:
        file_path (str): The path to the file.

    Returns:
        list[Document]: A list containing the loaded document.
    """
    loader = TextLoader(file_path)
    return loader.load()


def remove_special_tokens(documents: list[Document]) -> list[Document]:
    """Removes special tokens from document content.

    Args:
        documents (list[Document]): List of documents to process.

    Returns:
        list[Document]: List of documents with special tokens removed.
    """

    def _remove_special_tokens(text: str) -> str:
        text = text.replace("\n", " ")
        text = text.replace("\t", " ")
        text = text.replace("  ", " ")
        return text

    for doc in documents:
        doc.page_content = _remove_special_tokens(doc.page_content)
    return documents


def create_and_save_local(file_path: str, model_name: str) -> None:
    """Creates and saves local embeddings for a given file.

    Args:
        file_path (str): The path to the file.
        model_name (str): The name of the embedding model.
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
    """Loads local embeddings from disk.

    Args:
        file_path (str): The path to the file.
        model_name (str): The name of the embedding model.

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
) -> Any:
    """Loads a FAISS vector store from file, creates it if it doesn't exist.

    Args:
        file_path (str): The path to the file.
        model_name (str): The name of the embedding model.

    Returns:
        Any: The loaded FAISS vector store or None if loading fails.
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
