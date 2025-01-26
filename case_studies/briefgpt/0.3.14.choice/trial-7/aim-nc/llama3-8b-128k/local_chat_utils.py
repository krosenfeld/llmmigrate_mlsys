
import os
from langchain.embeddings import InstructEmbeddingModel
from langchain.text_processing import RecursiveTextSplitter

from summary_utils import doc_loader, remove_special_tokens
import streamlit as st

def create_and_save_local(file_path, model_name):
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings_model = InstructEmbeddingModel(model_name=model_name)
    doc = doc_loader(file_path)
    splitter = RecursiveTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.process(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    db = embeddings_model.index(processed_split_docs)
    db.save("local_embeddings", name)

def load_local_embeddings(file_path, model_name):
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings_model = InstructEmbeddingModel(model_name=model_name)
    db = embeddings_model.load("local_embeddings", name)
    return db

def load_db_from_file_and_create_if_not_exists_local(file_path, model_name):
    with st.spinner("Loading chat embeddings..."):
        try:
            db = load_local_embeddings(file_path, model_name)
            print("success")
        except Exception as e:
            print(f"not found: {e}")
            create_and_save_local(file_path, model_name)
            db = load_local_embeddings(file_path, model_name)
    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    return db
