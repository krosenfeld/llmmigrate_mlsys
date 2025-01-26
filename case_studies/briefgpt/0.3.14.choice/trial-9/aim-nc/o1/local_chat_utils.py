Below is a refactored version to target langchain==0.3.14 while preserving the same style, functionality, and structure. The main changes involve:  
• Using "from langchain.vectorstores import FAISS" (instead of "from langchain import FAISS")  
• Adjusting the save/load mechanism to remove the index_name parameter. Instead, each index is saved/loaded to/from a dedicated subfolder under "local_embeddings".  

--------------------------------------------------------------------------------

import os

import streamlit as st

# Updated import for FAISS
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

from summary_utils import doc_loader, remove_special_tokens


def create_and_save_local(file_path, model_name):
    """
    Load the file, create embeddings, split the documents,
    and store FAISS in a local folder dedicated to that file.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)

    # Create the FAISS vector store from documents
    db = FAISS.from_documents(processed_split_docs, embeddings)

    # Save in a subfolder within "local_embeddings" named after the file
    save_path = os.path.join("local_embeddings", name)
    db.save_local(save_path)


def load_local_embeddings(file_path, model_name):
    """
    Load local FAISS embeddings from a dedicated subfolder
    named after the file. 
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)

    # Load from the same subfolder used during save
    load_path = os.path.join("local_embeddings", name)
    db = FAISS.load_local(load_path, embeddings=embeddings)
    return db


def load_db_from_file_and_create_if_not_exists_local(file_path, model_name):
    """
    Load existing local embeddings or create new ones if not found.
    Provide visual feedback via streamlit.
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