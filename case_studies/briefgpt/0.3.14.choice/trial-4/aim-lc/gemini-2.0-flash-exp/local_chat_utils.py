
import os
from typing import Any

import streamlit as st
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceInstructEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_and_save_local(file_path: str, model_name: str) -> None:
    """Creates embeddings from a document and saves them locally."""
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path: str, model_name: str) -> FAISS:
    """Loads embeddings from a local directory."""
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    db = FAISS.load_local(
        folder_path="local_embeddings", index_name=name, embeddings=embeddings
    )
    return db


def load_db_from_file_and_create_if_not_exists_local(
    file_path: str, model_name: str
) -> Optional[FAISS]:
    """Loads embeddings from a file or creates them if they don't exist."""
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


def doc_loader(file_path: str) -> List[Document]:
    """Loads a document from a file."""
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    metadata = {"source": file_path}
    return [Document(page_content=text, metadata=metadata)]


def remove_special_tokens(documents: List[Document]) -> List[Document]:
    """Removes special tokens from the document content."""
    cleaned_documents = []
    for doc in documents:
        cleaned_text = re.sub(r"[^\x00-\x7F]+", "", doc.page_content)
        cleaned_documents.append(
            Document(page_content=cleaned_text, metadata=doc.metadata)
        )
    return cleaned_documents
