
import os

from langchain.embeddings import InstructEmbedding
from langchain.text_splitter import RecursiveTextSplitter
from langchain.vln.lm import FAISSIndex

import streamlit as st


def create_and_save_local(file_path, model_name):
    name = os.path.split(file_path)[1].split(".")[0]
    embedding = InstructEmbedding(model_name=model_name)
    doc = remove_special_tokens(doc_loader(file_path))
    splitter = RecursiveTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents([doc])
    db = FAISSIndex.from_documents(split_docs, embedding)
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path, model_name):
    name = os.path.split(file_path)[1].split(".")[0]
    embedding = InstructEmbedding(model_name=model_name)
    db = FAISSIndex.load_local(
        folder_path="local_embeddings", index_name=name, embedding=embedding
    )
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


def doc_loader(file_path):
    # implement your document loader here
    pass


def remove_special_tokens(doc):
    # implement your special token remover here
    pass
