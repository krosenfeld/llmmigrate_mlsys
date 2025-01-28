
import os
from typing import Any

import streamlit as st
from langchain_community.embeddings import HuggingFaceInstructEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.documents import Document

def doc_loader(file_path: str) -> list[Document]:
    """Loads a document from a file path.
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        metadata = {"source": file_path}
        return [Document(page_content=text, metadata=metadata)]
    except Exception as e:
        print(f"Error loading document: {e}")
        return []

def remove_special_tokens(split_docs: list[Document]) -> list[Document]:
    """Removes special tokens from a list of documents.
    """
    def replace_tokens(text: str) -> str:
        text = text.replace("\n", " ")
        text = text.replace("\\n", " ")
        text = text.replace("\t", " ")
        text = text.replace("\\t", " ")
        return text

    cleaned_docs = [
        Document(
            page_content=replace_tokens(doc.page_content),
            metadata=doc.metadata
        )
        for doc in split_docs
    ]
    return cleaned_docs

def create_and_save_local(file_path: str, model_name: str) -> None:
    """Creates and saves a local FAISS index from a file."""
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path: str, model_name: str) -> FAISS:
    """Loads a local FAISS index from disk."""
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    db = FAISS.load_local(
        folder_path="local_embeddings", index_name=name, embeddings=embeddings, allow_dangerous_deserialization=True
    )
    return db


def load_db_from_file_and_create_if_not_exists_local(
    file_path: str, model_name: str
) -> FAISS | None:
    """Loads a FAISS index from disk or creates it if it doesn't exist."""
    with st.spinner("Loading chat embeddings..."):
        try:
            db = load_local_embeddings(file_path, model_name)
            print("success")
        except Exception:
            print("not found")
            create_and_save_local(file_path, model_name)
            db = load_local_embeddings(file_path, model_name)
    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    return db
