
import os
from typing import Any
import streamlit as st

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceInstructEmbeddings
from langchain_community.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from summary_utils import doc_loader, remove_special_tokens


def create_and_save_local(file_path: str, model_name: str) -> None:
    """Creates and saves local embeddings for a given file.

    Args:
        file_path: The path to the file.
        model_name: The name of the HuggingFace Instruct model.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    docs = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(docs)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path: str, model_name: str) -> FAISS:
    """Loads local embeddings for a given file.

    Args:
        file_path: The path to the file.
        model_name: The name of the HuggingFace Instruct model.

    Returns:
        A FAISS vector store.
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
    """Loads embeddings from a local file or creates them if they don't exist.

    Args:
        file_path: The path to the file.
        model_name: The name of the HuggingFace Instruct model.

    Returns:
        A FAISS vector store or None if loading fails.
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
            st.error(f"An error occurred: {e}")
            return None
    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    return db
