
import os
from typing import Any

import streamlit as st
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceInstructEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.document_loaders import TextLoader


def doc_loader(file_path: str) -> List[Document]:
    """Loads a document from a file path.

    Args:
        file_path (str): The path to the file.

    Returns:
        List[Document]: A list containing the document, with metadata set to the filename.
    """
    filename = os.path.split(file_path)[1]
    loader = TextLoader(file_path)
    doc = loader.load()
    for d in doc:
        d.metadata["filename"] = filename
    return doc


def remove_special_tokens(docs: List[Document]) -> List[Document]:
    """Removes special tokens from the document content.

    Args:
        docs (List[Document]): A list of documents.

    Returns:
        List[Document]: A list of documents with special tokens removed from content.
    """
    for doc in docs:
        doc.page_content = doc.page_content.replace("\n", " ").replace("\t", " ")
    return docs


def create_and_save_local(file_path: str, model_name: str) -> None:
    """Creates embeddings from a document and saves them locally.

    Args:
        file_path (str): The path to the document.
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
    """Loads embeddings from local storage.

    Args:
        file_path (str): The path to the document.
        model_name (str): The name of the embedding model.

    Returns:
        FAISS: The loaded FAISS vector store.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    db = FAISS.load_local(
        folder_path="local_embeddings", embeddings=embeddings, index_name=name
    )
    return db


def load_db_from_file_and_create_if_not_exists_local(
    file_path: str, model_name: str
) -> Optional[FAISS]:
    """Loads embeddings from local storage, creates them if they do not exist.

    Args:
        file_path (str): The path to the document.
        model_name (str): The name of the embedding model.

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
        except Exception as e:
            print(f"An unexpected error occurred: {e}")
            db = None
    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    return db
