
import os
from typing import Any

import streamlit as st
from langchain_core.documents import Document

from langchain_community.embeddings import HuggingFaceInstructEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_and_save_local(file_path: str, model_name: str) -> None:
    """Creates embeddings from a document and saves them locally.

    Args:
        file_path: Path to the document.
        model_name: Name of the embedding model.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    doc = _doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = _remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path: str, model_name: str) -> FAISS:
    """Loads embeddings from local storage.

    Args:
        file_path: Path to the document.
        model_name: Name of the embedding model.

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
) -> FAISS:
    """Loads embeddings from local storage or creates them if they don't exist.

    Args:
        file_path: Path to the document.
        model_name: Name of the embedding model.

    Returns:
        FAISS: The loaded or created FAISS vector store.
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


def _doc_loader(file_path: str) -> list[Document]:
    """Loads a document from a file.

    Args:
        file_path: Path to the document.

    Returns:
        list[Document]: A list containing the document.
    """
    _, file_extension = os.path.splitext(file_path)
    if file_extension == ".txt":
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        return [Document(page_content=text)]
    else:
        raise ValueError(f"Unsupported file type: {file_extension}")


def _remove_special_tokens(documents: list[Document]) -> list[Document]:
    """Removes special tokens from a list of Documents.

    Args:
        documents: List of Documents.

    Returns:
        list[Document]: List of Documents with special tokens removed.
    """

    def _remove_special_tokens_from_text(text: str) -> str:
        """Removes special tokens from a single text.

        Args:
            text: Text to remove special tokens from.

        Returns:
            str: Text with special tokens removed.
        """
        # Define a regex pattern to match special tokens
        pattern = r"\[.*?\]"  # Matches any char within [] including [] itself
        # Replace all matches with an empty string
        return re.sub(pattern, "", text)

    processed_docs = []
    for doc in documents:
        processed_text = _remove_special_tokens_from_text(doc.page_content)
        processed_docs.append(Document(page_content=processed_text, metadata=doc.metadata))
    return processed_docs

