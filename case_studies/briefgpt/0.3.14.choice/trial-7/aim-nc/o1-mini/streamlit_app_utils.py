
import os
from io import StringIO

import PyPDF2
import streamlit as st
from langchain.chat_models import ChatOpenAI
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS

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

    :return: A string of text encoded in UTF-8.
    """
    pdf_reader = PyPDF2.PdfReader(pdf_file)
    text = StringIO()
    for page in pdf_reader.pages:
        extracted_text = page.extract_text()
        if extracted_text:
            text.write(extracted_text)
    return text.getvalue().encode("utf-8")


def check_gpt_4():
    """
    Check if the user has access to GPT-4.

    :return: True if the user has access to GPT-4, False otherwise.
    """
    try:
        llm = ChatOpenAI(model_name="gpt-4o")
        llm("Hi")
        return True
    except Exception:
        return False


def token_limit(doc, maximum=200000):
    """
    Check if a document has fewer tokens than a specified maximum.

    :param doc: The document to check.
    :param maximum: The maximum number of tokens allowed.

    :return: True if the document has fewer than the maximum number of tokens, False otherwise.
    """
    text = doc_to_text(doc)
    count = token_counter(text)
    st.debug(f"Token count: {count}")
    return count <= maximum


def token_minimum(doc, minimum=2000):
    """
    Check if a document has more tokens than a specified minimum.

    :param doc: The document to check.
    :param minimum: The minimum number of tokens required.

    :return: True if the document has more than the minimum number of tokens, False otherwise.
    """
    text = doc_to_text(doc)
    count = token_counter(text)
    return count >= minimum


def validate_api_key(model_name="gpt-4o-mini"):
    """
    Validate the provided OpenAI API key by making a test call.

    :param model_name: The model to test with.

    :return: True if the API key is valid, False otherwise.
    """
    try:
        llm = ChatOpenAI(model_name=model_name)
        llm("Hi")
        st.success("API Key is valid.")
        return True
    except Exception as e:
        st.warning("API key is invalid or OpenAI is having issues.")
        st.error(f"Error: {e}")
        return False


def create_chat_model_for_summary(use_gpt_4):
    """
    Create a chat model ensuring that the token limit of the overall summary is not exceeded.

    :param use_gpt_4: Whether to use GPT-4 or not.

    :return: An instance of ChatOpenAI.
    """
    if use_gpt_4:
        return ChatOpenAI(temperature=0, max_tokens=500, model_name="gpt-4o")
    else:
        return ChatOpenAI(temperature=0, max_tokens=250, model_name="gpt-4o-mini")


def process_summarize_button(file_or_transcript, use_gpt_4, find_clusters, is_file=True):
    """
    Processes the summarize button and displays the summary if input and doc size are valid.

    :param file_or_transcript: The file uploaded by the user or the transcript from the YouTube URL.
    :param use_gpt_4: Whether to use GPT-4 or not.
    :param find_clusters: Whether to find optimal clusters or not, experimental.
    :param is_file: Boolean indicating if the input is a file.

    :return: None
    """
    if not validate_input(file_or_transcript, use_gpt_4):
        return

    with st.spinner("Summarizing... please wait..."):
        if is_file:
            doc = doc_loader(file_or_transcript)
            map_prompt = file_map
            combine_prompt = file_combine
            _, tail = os.path.split(file_or_transcript)
            name = os.path.splitext(tail)[0]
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

        summary = doc_to_final_summary(
            doc,
            10,
            initial_prompt_list,
            final_prompt_list,
            use_gpt_4,
            find_clusters=find_clusters,
        )

        st.markdown(summary, unsafe_allow_html=True)
        summary_path = f"summaries/{name}_summary.txt"
        os.makedirs(os.path.dirname(summary_path), exist_ok=True)
        with open(summary_path, "w") as f:
            f.write(summary)
        st.text(f"Summary saved to {summary_path}")


def validate_doc_size(doc):
    """
    Validates the size of the document.

    :param doc: The document to validate.

    :return: True if the document size is within acceptable limits, False otherwise.
    """
    if not token_limit(doc, maximum=800000):
        st.warning("File or transcript is too large!")
        return False

    if not token_minimum(doc, minimum=2000):
        st.warning("File or transcript is too small!")
        return False

    return True


def validate_input(file_or_transcript, use_gpt_4):
    """
    Validates the user input and displays warnings if the input is invalid.

    :param file_or_transcript: The file uploaded by the user or the YouTube URL entered by the user.
    :param use_gpt_4: Whether the user wants to use GPT-4.

    :return: True if the input is valid, False otherwise.
    """
    if not file_or_transcript:
        st.warning("Please upload a file or enter a YouTube URL.")
        return False

    if not validate_api_key():
        st.warning("API key is not valid or OpenAI service is down.")
        return False

    if use_gpt_4 and not check_gpt_4():
        st.warning("API key does not have access to GPT-4.")
        return False

    return True


def generate_answer(db=None, llm_model=None, hypothetical=False):
    """
    Generates an answer based on user input and the provided database.

    :param db: The vector store database.
    :param llm_model: The language model to use.
    :param hypothetical: Whether to use a hypothetical context.

    :return: The system's message and sources.
    """
    user_message = st.session_state.get("text_input", "").strip()
    if db and user_message:
        with st.spinner("Generating answer..."):
            st.debug("About to call QA API")
            sys_message, sources = qa_from_db(user_message, db, llm_model, hypothetical)
            st.debug("Done calling QA API")
            st.session_state.history.append({"message": user_message, "is_user": True})
            st.session_state.history.append({"message": sys_message, "is_user": False})
            st.session_state.sources = [sources]
            return sys_message, sources
    else:
        st.warning("No input provided or database not loaded.")
        return None, None


def load_db_from_file_and_create_if_not_exists(file_path):
    """
    Loads chat embeddings from a file or creates them if they don't exist.

    :param file_path: The path to the embedding file.

    :return: The loaded or newly created vector store.
    """
    with st.spinner("Loading chat embeddings..."):
        try:
            db = load_chat_embeddings(file_path)
            st.debug("Embeddings loaded successfully.")
        except RuntimeError:
            st.warning("Embeddings not found. Creating new embeddings...")
            create_and_save_chat_embeddings(file_path)
            db = load_chat_embeddings(file_path)

    if db:
        st.success("Embeddings loaded successfully! You can start chatting below.")
    else:
        st.error("Failed to load chat embeddings.")
    return db


def load_dir_chat_embeddings(folder_path):
    """
    Loads directory-based chat embeddings.

    :param folder_path: The path to the directory containing embeddings.

    :return: The loaded FAISS vector store or None if loading failed.
    """
    name = os.path.splitext(os.path.basename(folder_path))[0]
    embeddings = OpenAIEmbeddings()
    try:
        db = FAISS.load_local(
            folder_path="directory_embeddings",
            index_name=name,
            embeddings=embeddings
        )
        st.success("Directory embeddings loaded successfully.")
        return db
    except Exception as e:
        st.error(f"Failed to load directory embeddings: {e}")
        return None
