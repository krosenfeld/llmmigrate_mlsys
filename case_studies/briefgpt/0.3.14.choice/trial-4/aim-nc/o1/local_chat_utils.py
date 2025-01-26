Below is an updated version of your code that should work with langchain==0.3.14. The overall flow, function signatures, and structure remain the same. The primary change involves using from langchain.vectorstores import FAISS and adjusting how save_local and load_local are called (by supplying a combined folder path rather than a separate index_name).

--------------------------------------------------------------------------------

import os

from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

from summary_utils import doc_loader, remove_special_tokens

import streamlit as st


def create_and_save_local(file_path, model_name):
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    folder_path = os.path.join("local_embeddings", name)
    db.save_local(folder_path)


def load_local_embeddings(file_path, model_name):
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    folder_path = os.path.join("local_embeddings", name)
    db = FAISS.load_local(folder_path, embeddings)
    return db


def load_db_from_file_and_create_if_not_exists_local(file_path, model_name):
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