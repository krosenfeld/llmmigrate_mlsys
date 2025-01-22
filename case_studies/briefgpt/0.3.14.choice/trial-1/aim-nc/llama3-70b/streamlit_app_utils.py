
import PyPDF2
from io import StringIO
from langchain.llm import LLMChain
from langchain.chains import ChatChain
from langchain.embeddings import OpenAIEmbeddings
from langchain.indexes import FAISS

import streamlit as st
import os
import sys

from chat_utils import (
    load_chat_embeddings,
    create_and_save_chat_embeddings,
    qa_from_db,
    doc_loader,
)

from my_prompts import file_map, file_combine, youtube_map, youtube_combine

from summary_utils import (
    doc_to_text,
    token_counter,
    summary_prompt_creator,
    doc_to_final_summary,
)


def pdf_to_text(pdf_file):
    """
    Convert a PDF file to a string of text.

    Args:
        pdf_file (str): Path to the PDF file.

    Returns:
        str: The text extracted from the PDF file.
    """
    with open(pdf_file, 'rb') as f:
        pdf = PyPDF2.PdfFileReader(f)
        text = ''
        for page in pdf.pages:
            text += page.extractText()
    return text


def create_llm_chain(use_gpt4):
    """
    Create an LLMChain instance.

    Args:
        use_gpt4 (bool): Whether to use GPT-4 or not.

    Returns:
        LLMChain: The created LLMChain instance.
    """
    if use_gpt4:
        llm = LLMChain(llm_type="gpt4")
    else:
        llm = LLMChain(llm_type="default")
    return llm


def create_chat_chain(llm):
    """
    Create a ChatChain instance.

    Args:
        llm (LLMChain): The LLMChain instance to use.

    Returns:
        ChatChain: The created ChatChain instance.
    """
    chat = ChatChain(llm=llm)
    return chat


def process_text(text, chat):
    """
    Process the text using the ChatChain instance.

    Args:
        text (str): The input text.
        chat (ChatChain): The ChatChain instance to use.

    Returns:
        str: The processed text.
    """
    response = chat.process_text(text)
    return response


def generate_answer(db, llm_model, hypothetical=False):
    user_message = st.session_state.text_input
    if db and user_message.strip() != "":
        with st.spinner("Generating answer..."):
            print("About to call API")
            sys_message, sources = qa_from_db(user_message, db, llm_model, hypothetical)
            print("Done calling API")
            st.session_state.history.append({"message": user_message, "is_user": True})
            st.session_state.history.append({"message": sys_message, "is_user": False})
            st.session_state.sources = []
            st.session_state.sources.append(sources)
            return sys_message, sources
    else:
        print(user_message)
        print("failed")
        print(db)


def load_db_from_file_and_create_if_not_exists(file_path):
    with st.spinner("Loading chat embeddings..."):
        try:
            db = load_chat_embeddings(file_path)
            print("success")
        except RuntimeError:
            print("not found")
            create_and_save_chat_embeddings(file_path)
            db = load_chat_embeddings(file_path)
    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    return db


def load_dir_chat_embeddings(file_path):
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = OpenAIEmbeddings()
    try:
        db = FAISS.load_local(
            folder_path="directory_embeddings", index_name=name, embeddings=embeddings
        )
        st.success("Embeddings loaded successfully.")
    except Exception:
        st.warning("Loading embeddings failed. Please try again.")
        return None

    return db


# Refactored functions
def process_file(file_path, use_gpt4):
    llm = create_llm_chain(use_gpt4)
    chat = create_chat_chain(llm)
    text = pdf_to_text(file_path)
    response = process_text(text, chat)
    return response


def validate_input(file_or_transcript, use_gpt_4):
    if file_or_transcript is None:
        st.warning("Please upload a file or enter a YouTube URL.")
        return False

    if not validate_api_key():
        st.warning("Key not valid or API is down.")
        return False

    if use_gpt_4 and not check_gpt_4():
        st.warning("Key not valid for GPT-4.")
        return False

    return True


def validate_doc_size(doc):
    if not token_limit(doc, 800000):
        st.warning("File or transcript too big!")
        return False

    if not token_minimum(doc, 2000):
        st.warning("File or transcript too small!")
        return False
    return True


def process_transcript(transcript, use_gpt4):
    llm = create_llm_chain(use_gpt4)
    chat = create_chat_chain(llm)
    response = process_text(transcript, chat)
    return response


# Example usage:
file_path = "path/to/file.pdf"
transcript = "Hello, world!"
use_gpt4 = True

response_file = process_file(file_path, use_gpt4)
print(response_file)

response_transcript = process_transcript(transcript, use_gpt4)
print(response_transcript)
