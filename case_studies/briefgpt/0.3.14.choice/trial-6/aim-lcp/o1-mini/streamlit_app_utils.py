
import PyPDF2
from io import StringIO

from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.messages import HumanMessage

from chat_utils import (
    load_chat_embeddings,
    create_and_save_chat_embeddings,
    qa_from_db,
    doc_loader,
)

import streamlit as st

from my_prompts import file_map, file_combine, youtube_map, youtube_combine

import os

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
        extracted_text = p.extract_text()
        if extracted_text:
            text.write(extracted_text)
    return text.getvalue().encode("utf-8")


def check_gpt_4():
    """
    Check if the user has access to GPT-4o.

    :return: True if the user has access to GPT-4o, False otherwise.
    """
    try:
        llm = ChatOpenAI(model_name="gpt-4o")
        response = llm.invoke([HumanMessage(content="Hi")])
        return True
    except Exception:
        return False


def token_limit(doc, maximum=200000):
    """
    Check if a document has more tokens than a specified maximum.

    :param doc: The langchain Document object to check.

    :param maximum: The maximum number of tokens allowed.

    :return: True if the document has less than the maximum number of tokens, False otherwise.
    """
    text = doc_to_text(doc)
    count = token_counter(text)
    print(f"Token count: {count}")
    return count <= maximum


def token_minimum(doc, minimum=2000):
    """
    Check if a document has more tokens than a specified minimum.

    :param doc: The langchain Document object to check.

    :param minimum: The minimum number of tokens allowed.

    :return: True if the document has more than the minimum number of tokens, False otherwise.
    """
    text = doc_to_text(doc)
    count = token_counter(text)
    print(f"Token count: {count}")
    return count >= minimum


def validate_api_key(model_name="gpt-4o-mini"):
    """
    Validate the OpenAI API key by making a test call to the specified model.

    :param model_name: The model name to test the API key with.

    :return: True if the API key is valid, False otherwise.
    """
    try:
        llm = ChatOpenAI(model_name=model_name)
        response = llm.invoke([HumanMessage(content="Hi")])
        print("API Key is valid")
        return True
    except Exception as e:
        print(f"API Key validation error: {e}")
        st.warning("API key is invalid or OpenAI is having issues.")
        return False


def create_chat_model_for_summary(use_gpt_4):
    """
    Create a chat model ensuring that the token limit of the overall summary is not exceeded.
    GPT-4 models have a higher token limit compared to smaller models.

    :param use_gpt_4: Whether to use GPT-4 or not.

    :return: An instance of ChatOpenAI with the specified settings.
    """
    if use_gpt_4:
        return ChatOpenAI(temperature=0, max_tokens=500, model_name="gpt-4o")
    else:
        return ChatOpenAI(temperature=0, max_tokens=250, model_name="gpt-4o-mini")


def process_summarize_button(file_or_transcript, use_gpt_4, find_clusters, file=True):
    """
    Processes the summarize button, and displays the summary if input and doc size are valid.

    :param file_or_transcript: The file uploaded by the user or the transcript from the YouTube URL.

    :param use_gpt_4: Whether to use GPT-4 or not.

    :param find_clusters: Whether to find optimal clusters or not; experimental feature.

    :param file: Boolean indicating if the input is a file.

    :return: None
    """
    if not validate_input(file_or_transcript, use_gpt_4):
        return

    with st.spinner("Summarizing... please wait..."):
        if file:
            doc = doc_loader(file_or_transcript)
            map_prompt = file_map
            combine_prompt = file_combine
            _, tail = os.path.split(file_or_transcript)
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
                find_clusters,
            )
        else:
            summary = doc_to_final_summary(
                doc, 10, initial_prompt_list, final_prompt_list, use_gpt_4
            )

        st.markdown(summary, unsafe_allow_html=True)
        summary_path = f"summaries/{name}_summary.txt"
        with open(summary_path, "w") as f:
            f.write(summary)
        st.text(f"Summary saved to {summary_path}")


def validate_doc_size(doc):
    """
    Validates the size of the document based on token counts.

    :param doc: The langchain Document object to validate.

    :return: True if the document size is within specified limits, False otherwise.
    """
    if not token_limit(doc, 800000):
        st.warning("File or transcript is too big!")
        return False

    if not token_minimum(doc, 2000):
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
    if file_or_transcript is None:
        st.warning("Please upload a file or enter a YouTube URL.")
        return False

    if not validate_api_key():
        st.warning("Key is not valid or OpenAI is having issues.")
        return False

    if use_gpt_4 and not check_gpt_4():
        st.warning("API key does not have access to GPT-4.")
        return False

    return True


def generate_answer(db=None, llm_model=None, hypothetical=False):
    """
    Generates an answer based on user input and updates the session state.

    :param db: The FAISS vector store database.

    :param llm_model: The language model to use for generating the answer.

    :param hypothetical: Whether to generate a hypothetical answer.

    :return: The system message and sources if successful, None otherwise.
    """
    user_message = st.session_state.text_input
    if db and user_message.strip():
        with st.spinner("Generating answer..."):
            print("About to call API")
            sys_message, sources = qa_from_db(user_message, db, llm_model, hypothetical)
            print("Done calling API")
            st.session_state.history.append({"message": user_message, "is_user": True})
            st.session_state.history.append({"message": sys_message, "is_user": False})
            st.session_state.sources = [sources]
            return sys_message, sources
    else:
        print(f"User message: {user_message}")
        print(f"Database: {db}")
        print("Failed to generate answer.")
        return None


def load_db_from_file_and_create_if_not_exists(file_path):
    """
    Loads chat embeddings from a file. If the embeddings do not exist, it creates and saves them.

    :param file_path: The path to the embeddings file.

    :return: The FAISS vector store database if loaded successfully, None otherwise.
    """
    with st.spinner("Loading chat embeddings..."):
        try:
            db = load_chat_embeddings(file_path)
            print("Embeddings loaded successfully.")
        except RuntimeError:
            print("Embeddings not found. Creating and saving new embeddings.")
            create_and_save_chat_embeddings(file_path)
            db = load_chat_embeddings(file_path)

    if db:
        st.success("Embeddings loaded successfully! Start a chat below.")
    else:
        st.warning("Failed to load chat embeddings.")

    return db


def load_dir_chat_embeddings(file_path):
    """
    Loads FAISS vector store embeddings from a directory.

    :param file_path: The path to the embeddings file.

    :return: The FAISS vector store database if loaded successfully, None otherwise.
    """
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = OpenAIEmbeddings()
    try:
        db = FAISS.load_local(
            folder_path="directory_embeddings",
            index_name=name,
            embeddings=embeddings
        )
        st.success("Embeddings loaded successfully.")
    except Exception as e:
        st.warning("Loading embeddings failed. Please try again.")
        print(f"Error loading FAISS embeddings: {e}")
        return None

    return db
