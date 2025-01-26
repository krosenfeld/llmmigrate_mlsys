Below is a refactored version of your code that uses the updated FAISS and text splitter APIs while preserving the same overall structure and functionality. The changes primarily involve:  
• Importing FAISS from langchain_community.vectorstores instead of langchain  
• Importing RecursiveCharacterTextSplitter from langchain_text_splitters  
• Adjusting the call to FAISS.from_texts (instead of from_documents) to keep metadata.  

--------------------------------------------------------------------------------

import os

import streamlit as st

# Updated imports for FAISS and text splitting
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
# If you’ve installed the separate "langchain_text_splitters" package:
# from langchain_text_splitters import RecursiveCharacterTextSplitter

# Depending on your langchain installation, you may need to update the import:
# from langchain.embeddings import HuggingFaceInstructEmbeddings
# If HuggingFaceInstructEmbeddings resides in another module, adjust accordingly:
from langchain.embeddings import HuggingFaceInstructEmbeddings

from summary_utils import doc_loader, remove_special_tokens


def create_and_save_local(file_path, model_name):
    """Create a local FAISS index and save it for reloading later."""
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    doc = doc_loader(file_path)

    # Split documents using recursive character splitting
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)

    # FAISS no longer has from_documents, so convert Document -> text + metadata
    texts = [d.page_content for d in processed_split_docs]
    metadatas = [d.metadata for d in processed_split_docs]

    db = FAISS.from_texts(texts, embeddings, metadatas=metadatas)
    db.save_local(folder_path="local_embeddings", index_name=name)


def load_local_embeddings(file_path, model_name):
    """Load a previously saved FAISS index from local storage."""
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)

    # load_local signature requires folder_path, embeddings, and index_name
    db = FAISS.load_local(folder_path="local_embeddings", embeddings=embeddings, index_name=name)
    return db


def load_db_from_file_and_create_if_not_exists_local(file_path, model_name):
    """Helper function to load a local FAISS DB if present, otherwise create and save it."""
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

--------------------------------------------------------------------------------

Explanation of Changes:  
• from langchain_community.vectorstores import FAISS is used instead of from langchain import FAISS.  
• Replace FAISS.from_documents(...) with FAISS.from_texts(...), manually passing in page_content and metadata.  
• Keep the calls to db.save_local and FAISS.load_local, which have compatible signatures in the updated library.  
• The text splitter import has been adjusted. If you are using the newer separate package, uncomment the line from langchain_text_splitters import RecursiveCharacterTextSplitter accordingly.  

This version ensures that the code remains aligned with the newer langchain-ecosystem structure while preserving your original functions, naming, and logic.