Below is a refactored version of the code that uses the current LangChain import paths and APIs. The core functionality, style, and structure remain the same, but calls to the outdated "call_as_llm" methods have been replaced with the recommended usage (e.g., "predict"), and references to FAISS and Embeddings have been updated to match the current LangChain library structure.

--------------------------------------------------------------------------------

import PyPDF2
import streamlit as st
import os

from io import StringIO

# Updated imports for LangChain
from langchain.vectorstores import FAISS
from langchain.chat_models import ChatOpenAI
from langchain.embeddings.openai import OpenAIEmbeddings

# Local imports (unchanged)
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

    :param pdf_file: The PDF file to convert.
    :return: A string of text.
    """
    pdf_reader = PyPDF2.PdfReader(pdf_file)
    text = StringIO()
    for i in range(len(pdf_reader.pages)):
        p = pdf_reader.pages[i]
        text.write(p.extract_text())
    return text.getvalue().encode("utf-8")


def check_gpt_4():
    """
    Check if the user has access to GPT-4o.
    :return: True if the user has access to GPT-4o, False otherwise.
    """
    try:
        # Replaced .call_as_llm("Hi") with .predict("Hi")
        ChatOpenAI(model_name="gpt-4o").predict("Hi")
        return True
    except Exception:
        return False


def token_limit(doc, maximum=200000):
    """
    Check if a document has more tokens than a specified maximum.
    :param doc: The Document object to check.
    :param maximum: The maximum number of tokens allowed.
    :return: True if the document has less than the maximum, False otherwise.
    """
    text = doc_to_text(doc)
    count = token_counter(text)
    print(count)
    return count <= maximum


def token_minimum(doc, minimum=2000):
    """
    Check if a document has more tokens than a specified minimum.
    :param doc: The Document object to check.
    :param minimum: The minimum number of tokens required.
    :return: True if it has more than the minimum, False otherwise.
    """
    text = doc_to_text(doc)
    count = token_counter(text)
    return count >= minimum


def validate_api_key(model_name="gpt-4o-mini"):
    """
    Validate the API key by attempting a simple call to the model.
    :param model_name: The name of the model to test (defaults to "gpt-4o-mini").
    :return: True if valid, False otherwise.
    """
    try:
        # Replaced .call_as_llm("Hi") with .predict("Hi")
        ChatOpenAI(model_name=model_name).predict("Hi")
        print("API Key is valid")
        return True
    except Exception as e:
        print(e)
        st.warning("API key is invalid or OpenAI is having issues.")
        print("Invalid API key.")
        return False


def create_chat_model_for_summary(use_gpt_4):
    """
    Create a ChatOpenAI model for summarization (GPT-4 if available, else fallback).
    :param use_gpt_4: Whether to use GPT-4 or not.
    :return: A ChatOpenAI instance.
    """
    if use_gpt_4:
        return ChatOpenAI(temperature=0, max_tokens=500, model_name="gpt-4o")
    else:
        return ChatOpenAI(temperature=0, max_tokens=250, model_name="gpt-4o-mini")


def process_summarize_button(file_or_transcript, use_gpt_4, find_clusters, file=True):
    """
    Process the "Summarize" button and display the summary if valid.
    :param file_or_transcript: The file path or transcript to summarize.
    :param use_gpt_4: Whether to use GPT-4.
    :param find_clusters: Experimental, to find optimal clusters or not.
    :param file: Flag indicating whether it's a file or transcript content.
    :return: None
    """
    if not validate_input(file_or_transcript, use_gpt_4):
        return

    with st.spinner("Summarizing... please wait..."):
        if file:
            doc = doc_loader(file_or_transcript)
            map_prompt = file_map
            combine_prompt = file_combine
            head, tail = os.path.split(file_or_transcript)
            name = tail.split(".")[0]
        else:
            doc = file_or_transcript
            map_prompt = youtube_map
            combine_prompt = youtube_combine
            name = str(file_or_transcript)[30:44].strip()

        llm = create_chat_model_for_summary(use_gpt_4)
        initial_prompt_list = summary_prompt_creator(map_prompt, "text", llm)
        final_prompt_list = summary_prompt_creator(combine_prompt, "text", llm)

        if not validate_doc_size(doc):
            return

        if find_clusters:
            summary = doc_to_final_summary(
                doc,
                10,
                initial_prompt_list,
                final_prompt_list,
                use_gpt_4,
                find_clusters=True,
            )
        else:
            summary = doc_to_final_summary(
                doc,
                10,
                initial_prompt_list,
                final_prompt_list,
                use_gpt_4,
            )

        st.markdown(summary, unsafe_allow_html=True)
        with open(f"summaries/{name}_summary.txt", "w") as f:
            f.write(summary)
        st.text(f"Summary saved to summaries/{name}_summary.txt")


def validate_doc_size(doc):
    """
    Validate the size (in tokens) of the document.
    :param doc: The Document to validate.
    :return: True if valid, False otherwise.
    """
    if not token_limit(doc, 800000):
        st.warning("File or transcript too big!")
        return False

    if not token_minimum(doc, 2000):
        st.warning("File or transcript too small!")
        return False
    return True


def validate_input(file_or_transcript, use_gpt_4):
    """
    Validate user input and display messages if invalid.
    :param file_or_transcript: The user-uploaded file or YouTube URL.
    :param use_gpt_4: Whether GPT-4 is requested.
    :return: True if valid, False otherwise.
    """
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


def generate_answer(db=None, llm_model=None, hypothetical=False):
    """
    Generate an answer to the user's query using the provided database and model.
    :param db: The loaded vector store or embeddings DB.
    :param llm_model: The ChatOpenAI model to use for QA.
    :param hypothetical: Whether to allow hypothetical answers.
    :return: The system message and sources (if any).
    """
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
    """
    Load chat embeddings from a file, and create them if they don't exist already.
    :param file_path: Path to the file for creating/loading embeddings.
    :return: The loaded FAISS index (database).
    """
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
    """
    Load a FAISS index for an entire directory of embeddings, given a file name.
    :param file_path: Path to the file used to generate the index name.
    :return: The loaded FAISS index, or None if load failed.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = OpenAIEmbeddings()
    try:
        db = FAISS.load_local(
            folder_path="directory_embeddings",
            index_name=name,
            embeddings=embeddings
        )
        st.success("Embeddings loaded successfully.")
    except Exception:
        st.warning("Loading embeddings failed. Please try again.")
        return None
    return db

--------------------------------------------------------------------------------

Explanation of Changes:
1. Replaced from langchain import FAISS with from langchain.vectorstores import FAISS.
2. Replaced from langchain.embeddings import OpenAIEmbeddings with from langchain.embeddings.openai import OpenAIEmbeddings (recommended pattern).
3. Replaced all .call_as_llm("...") calls with .predict("..."), which is the current recommended interface for ChatOpenAI.
4. Retained all other code structure, logic, and docstrings.