
import os
import logging
from typing import Any

import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceInstructEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def doc_loader(file_path: str) -> list[Document]:
    """Loads a document from a file path.

    Args:
        file_path: The path to the file.

    Returns:
        A list of Document objects.
    """
    try:
        _, file_extension = os.path.splitext(file_path)
        if file_extension == ".txt":
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
        elif file_extension == ".pdf":
            try:
                import pypdf
            except ImportError:
                raise ImportError(
                    "Could not import pypdf python package. "
                    "Please install it with `pip install pypdf`."
                )
            with open(file_path, "rb") as f:
                pdf_reader = pypdf.PdfReader(f)
                text = "\n".join(page.extract_text() for page in pdf_reader.pages)
        elif file_extension == ".docx":
            try:
                import docx
            except ImportError:
                raise ImportError(
                    "Could not import docx python package. "
                    "Please install it with `pip install python-docx`."
                )
            doc = docx.Document(file_path)
            text = "\n".join(paragraph.text for paragraph in doc.paragraphs)
        else:
            raise ValueError(f"Unsupported file type: {file_extension}")
        return [Document(page_content=text)]
    except Exception as e:
        logger.error(f"Error loading document from {file_path}: {e}")
        return []


def remove_special_tokens(documents: list[Document]) -> list[Document]:
    """Removes special tokens from the documents' page content.

    Args:
        documents: A list of Document objects.

    Returns:
        A list of Document objects with special tokens removed from page content.
    """
    try:
        # Define a regex pattern to match special tokens
        special_token_pattern = r"<\|.*?\|>"
        processed_documents = [
            Document(
                page_content=re.sub(
                    special_token_pattern, "", doc.page_content
                ).strip(),
                metadata=doc.metadata,
            )
            for doc in documents
        ]
        return processed_documents
    except Exception as e:
        logger.error(f"Error removing special tokens: {e}")
        return documents


def create_and_save_local(file_path: str, model_name: str) -> None:
    """Creates embeddings from a document and saves them locally.

    Args:
        file_path: The path to the document file.
        model_name: The name of the embedding model to use.
    """
    try:
        name = os.path.split(file_path)[1].split(".")[0]
        embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
        doc = doc_loader(file_path)
        if not doc:
            st.error(f"Failed to load document from {file_path}")
            return
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        split_docs = splitter.split_documents(doc)
        processed_split_docs = remove_special_tokens(split_docs)
        db = FAISS.from_documents(processed_split_docs, embeddings)
        db.save_local(folder_path="local_embeddings", index_name=name)
        st.success(f"Embeddings created and saved locally for {name}")
    except Exception as e:
        logger.error(f"Error creating and saving embeddings for {file_path}: {e}")
        st.error(
            f"Failed to create and save embeddings. Check logs for more details."
        )


def load_local_embeddings(file_path: str, model_name: str) -> FAISS:
    """Loads embeddings from a local directory.

    Args:
        file_path: The path to the document file used to create the embeddings.
        model_name: The name of the embedding model to use.

    Returns:
        A FAISS object containing the loaded embeddings.
    """
    try:
        name = os.path.split(file_path)[1].split(".")[0]
        embeddings = HuggingFaceInstructEmbeddings(model_name=model_name)
        db = FAISS.load_local(
            folder_path="local_embeddings", index_name=name, embeddings=embeddings
        )
        return db
    except Exception as e:
        logger.error(f"Error loading embeddings from local for {file_path}: {e}")
        raise RuntimeError(f"Failed to load local embeddings: {e}") from e


def load_db_from_file_and_create_if_not_exists_local(
    file_path: str, model_name: str
) -> FAISS | None:
    """Loads embeddings from local if they exist, otherwise creates and saves them.

    Args:
        file_path: The path to the document file.
        model_name: The name of the embedding model to use.

    Returns:
        A FAISS object containing the loaded or created embeddings, or None on failure.
    """
    with st.spinner("Loading chat embeddings..."):
        try:
            db = load_local_embeddings(file_path, model_name)
            logger.info("Successfully loaded embeddings from local.")
            st.success("Loaded successfully! Start a chat below.")
            return db
        except RuntimeError:
            logger.info(
                "Embeddings not found locally, creating and saving new embeddings."
            )
            create_and_save_local(file_path, model_name)
            try:
                db = load_local_embeddings(file_path, model_name)
                st.success("Loaded successfully! Start a chat below.")
                return db
            except RuntimeError:
                st.warning("Something went wrong... failed to load chat embeddings.")
                return None

        except Exception as e:
            logger.error(
                f"An unexpected error occurred during loading/creation process: {e}"
            )
            st.warning("Something went wrong... failed to load chat embeddings.")
            return None
