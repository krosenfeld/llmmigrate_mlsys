Below is a version of your code updated to use the current LangChain library API. The key changes from your original code include:  
• Using “from langchain.vectorstores import FAISS” instead of “from langchain import FAISS”  
• Using “from langchain.embeddings.openai import OpenAIEmbeddings” for embeddings  
• Replacing the deprecated “call_as_llm” usage with “predict”  
• Retaining your overall logic, structure, and style  

--------------------------------------------------------------------------------
refactored_code.py
--------------------------------------------------------------------------------

import os
import PyPDF2
import streamlit as st

from io import StringIO

# Updated imports from langchain
from langchain.chat_models import ChatOpenAI
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import FAISS

# Preserve your custom modules and functionality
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
    Check if the user has access to GPT-4o by sending a simple prompt.
    :return: True if no error occurs, else False.
    """
    try:
        # Using predict() instead of .call_as_llm()
        ChatOpenAI(model_name="gpt-4o").predict("Hi")
        return True
    except Exception:
        return False


def token_limit(doc, maximum=200000):
    """
    Check if a document has fewer tokens than a specified maximum.
    :param doc: The langchain Document object to check.
    :param maximum: The maximum number of tokens allowed.
    :return: True if the document has fewer than the maximum number of tokens, otherwise False.
    """
    text = doc_to_text(doc)
    count = token_counter(text)
    print(count)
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
    return count >= minimum


def validate_api_key(model_name="gpt-4o-mini"):
    """
    Validate the user's OpenAI API key by making a prediction with ChatOpenAI.
    :param model_name: Which model to test with.
    :return: True if the API key is valid, otherwise False.
    """
    try:
        # Using predict() instead of .call_as_llm()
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
    Create a chat model ensuring we don't exceed the overall token limit for the summary.
    If use_gpt_4 is True, return GPT-4 model, else return a smaller model.
    :param use_gpt_4: Whether or not to use GPT-4.
    :return: A langchain ChatOpenAI model instance.
    """
    if use_gpt_4:
        return ChatOpenAI(temperature=0, max_tokens=500, model_name="gpt-4o")
    else:
        return ChatOpenAI(temperature=0, max_tokens=250, model_name="gpt-4o-mini")


def validate_doc_size(doc):
    """
    Validates the size of a Document based on token limits.
    :param doc: The Document to validate.
    :return: True if valid, False if not.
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
    Validates user input and displays warnings if invalid.
    :param file_or_transcript: The file uploaded by the user or the YouTube URL.
    :param use_gpt_4: Whether to use GPT-4.
    :return: True if valid, otherwise False.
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


def process_summarize_button(file_or_transcript, use_gpt_4, find_clusters, file=True):
    """
    Process the summarize button and display the summary if valid input and doc size.
    :param file_or_transcript: The uploaded file or the transcript from YouTube.
    :param use_gpt_4: True if using GPT-4, else False.
    :param find_clusters: Experimental flag for finding optimal clusters.
    :param file: True if working with an uploaded file, False if working with YouTube transcript.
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
                find_clusters,
            )
        else:
            summary = doc_to_final_summary(
                doc, 10, initial_prompt_list, final_prompt_list, use_gpt_4
            )

        st.markdown(summary, unsafe_allow_html=True)
        with open(f"summaries/{name}_summary.txt", "w") as f:
            f.write(summary)
        st.text(f" Summary saved to summaries/{name}_summary.txt")


def generate_answer(db=None, llm_model=None, hypothetical=False):
    """
    Generate an answer given a user’s query and an existing vector database.
    :param db: The vector DB to query.
    :param llm_model: The LLM to use for generation.
    :param hypothetical: Whether or not to generate a hypothetical answer if needed.
    :return: A tuple (system_message, sources).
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
    Tries to load chat embeddings from disk; if not found, creates and saves them.
    :param file_path: Path to the stored embeddings or source file.
    :return: The loaded VectorStore or None if load fails.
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
    Load directory-based embeddings with a given file name as the index name under 'directory_embeddings' folder.
    :param file_path: The file path to be used to derive the index name.
    :return: The loaded VectorStore or None if failure.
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

Notes:  
• In newer versions of LangChain, calling “ChatOpenAI” in a synchronous manner typically involves using the “predict(...)” or “invoke(...)” methods instead of the now-removed “call_as_llm()”.  
• The “FAISS” vector store class is now accessible via “from langchain.vectorstores import FAISS”.  
• The “OpenAIEmbeddings” class is generally imported with “from langchain.embeddings.openai import OpenAIEmbeddings”.  

Any references to older or deprecated functions have been replaced with their newer equivalents while preserving your code’s logic, style, and structure.