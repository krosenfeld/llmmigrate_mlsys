
import os
from typing import Any

import streamlit as st
from langchain_community.embeddings import HuggingFaceInstructEmbeddings
from langchain_community.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# Assuming summary_utils.py is in the same directory or in a path that can be imported
# If it's not, you'll need to adjust the import
try:
    from summary_utils import doc_loader, remove_special_tokens
except ImportError:
    print("summary_utils.py not found. Please ensure it is in the same directory or import path.")
    # Define dummy functions if import fails to avoid errors
    def doc_loader(file_path: str) -> list[Document]:
        return [Document(page_content="Dummy document content", metadata={"source": file_path})]

    def remove_special_tokens(docs: list[Document]) -> list[Document]:
        return docs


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
    """Loads embeddings from a local FAISS index."""
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
    db = FAISS.load_local(
        folder_path="local_embeddings", index_name=name, embeddings=embeddings, allow_dangerous_deserialization=True
    )
    return db


def load_db_from_file_and_create_if_not_exists_local(
    file_path: str, model_name: str
) -> Optional[FAISS]:
    """Loads a FAISS index from a file, creating it if it doesn't exist."""
    with st.spinner("Loading chat embeddings..."):
        db: Optional[FAISS] = None
        try:
            db = load_local_embeddings(file_path, model_name)
            print("success")
        except RuntimeError:
            print("not found")
            create_and_save_local(file_path, model_name)
            db = load_local_embeddings(file_path, model_name)
        except Exception as e:
             st.error(f"Error loading embeddings: {e}")
             return None

    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    return db


if __name__ == "__main__":
    # Example usage:
    file_path = "example.txt"  # Replace with your file path
    model_name = "hkunlp/instructor-xl"  # Replace with your model name

    # Create a dummy example file for demonstration
    with open(file_path, "w") as f:
        f.write("This is an example document for testing purposes.\nIt has multiple lines.")

    db = load_db_from_file_and_create_if_not_exists_local(file_path, model_name)

    if db:
        # Example of using the loaded FAISS index (similarity search)
        query = "testing"
        results = db.similarity_search(query, k=2)
        print(f"\nResults for query '{query}':")
        for doc in results:
            print(f"- {doc.page_content}")
    else:
        print("Failed to load or create the vector store.")
    
    # Clean up the dummy file
    os.remove(file_path)
    
    # Clean up the local embeddings directory
    import shutil
    try:
        shutil.rmtree("local_embeddings")
    except FileNotFoundError:
        pass
