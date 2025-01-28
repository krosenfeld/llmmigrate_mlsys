
import os

from langchain.llm import HuggingFaceHub, LLMChain
from langchain.chains.faiss import FAISSIndex
from langchain.text_splitter import RecursiveCharacterTextSplitter

from summary_utils import doc_loader, remove_special_tokens

import streamlit as st


def create_and_save_local(file_path, model_name):
    name = os.path.split(file_path)[1].split(".")[0]
    llm_chain = LLMChain(llm=HuggingFaceHub(model_name=model_name))
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    faiss_index = FAISSIndex.from_documents(processed_split_docs, llm_chain)
    faiss_index.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path, model_name):
    name = os.path.split(file_path)[1].split(".")[0]
    llm_chain = LLMChain(llm=HuggingFaceHub(model_name=model_name))
    faiss_index = FAISSIndex.load_local(
        folder_path="local_embeddings", index_name=name, llm_chain=llm_chain
    )
    return faiss_index


def load_db_from_file_and_create_if_not_exists_local(file_path, model_name):
    with st.spinner("Loading chat embeddings..."):
        try:
            faiss_index = load_local_embeddings(file_path, model_name)
            print("success")
        except RuntimeError:
            print("not found")
            create_and_save_local(file_path, model_name)
            faiss_index = load_local_embeddings(file_path, model_name)
    if faiss_index:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    return faiss_index
