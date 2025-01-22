
import os
from typing import Any

import streamlit as st
from langchain_core.documents import Document

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceInstructEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


def doc_loader(file_path: str) -> List[Document]:
    """Loads a document from a file path.

    Args:
        file_path: Path to the file to load.

    Returns:
        A list containing a single Document object.
    """
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        return [Document(page_content=text)]
    except Exception as e:
        print(f"Error loading document: {e}")
        return []


def remove_special_tokens(documents: List[Document]) -> List[Document]:
    """Removes special tokens from a list of documents.

    Args:
        documents: List of Document objects.

    Returns:
        List of Document objects with special tokens removed.
    """
    def _remove_special_tokens(text: str) -> str:
      text = text.replace("\n", " ")
      text = text.replace("\t", " ")
      return text
    
    return [
        Document(
            page_content=_remove_special_tokens(doc.page_content),
            metadata=doc.metadata,
        )
        for doc in documents
    ]


def create_and_save_local(file_path: str, model_name: str) -> None:
    """Creates embeddings and saves them locally.

    Args:
        file_path: Path to the file to create embeddings from.
        model_name: Name of the embedding model to use.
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
        file_path: Path to the file associated with the embeddings.
        model_name: Name of the embedding model used.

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
    """Loads embeddings from local storage or creates them if they don't exist.

    Args:
        file_path: Path to the file to load embeddings for.
        model_name: Name of the embedding model to use.

    Returns:
        FAISS: The loaded or created FAISS vector store, or None if loading fails.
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
