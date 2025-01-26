Below is one way to refactor your code to work with langchain==0.3.14. The main change is that FAISS now resides in langchain.vectorstores (rather than langchain) and uses folder_path strings (rather than folder_path plus a separate index_name) when saving and loading indices.

--------------------------------------------------------------------------------
import os

import streamlit as st

from langchain.embeddings.huggingface import HuggingFaceInstructEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS

from summary_utils import doc_loader, remove_special_tokens


def create_and_save_local(file_path, model_name):
    """Create a local FAISS index for the given file and save it."""
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    # Save each FAISS index under local_embeddings/<document_name>
    db.save_local(folder_path=os.path.join("local_embeddings", name))


def load_local_embeddings(file_path, model_name):
    """Load a local FAISS index for the given file."""
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    # Load from local_embeddings/<document_name>
    db = FAISS.load_local(folder_path=os.path.join("local_embeddings", name),
                          embeddings=embeddings)
    return db


def load_db_from_file_and_create_if_not_exists_local(file_path, model_name):
    """Load or create local DB embeddings, returning a FAISS instance."""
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

Explanation of changes:
• The FAISS vector store is now imported from langchain.vectorstores instead of langchain.  
• The save_local and load_local API now only accepts a single folder_path argument, so each document’s index is stored under local_embeddings/<doc_name>.  
• The rest of the code (text splitting, loading documents, removing tokens, etc.) remains structurally the same as in your original example.