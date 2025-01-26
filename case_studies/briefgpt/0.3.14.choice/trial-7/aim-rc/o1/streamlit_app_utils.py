Below is a version of your code updated to use the newer LangChain import paths and methods, maintaining your original logic, structure, and functionality. The primary change is replacing the old “call_as_llm” usage with the current “predict” method, and updating the FAISS import.

--------------------------------------------------------------------------------
refactored_code.py
--------------------------------------------------------------------------------

import os
import PyPDF2
import streamlit as st

from io import StringIO

# Updated imports from langchain
from langchain.vectorstores import FAISS
from langchain.chat_models import ChatOpenAI
from langchain.embeddings import OpenAIEmbeddings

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
        # Changed call_as_llm(...) to predict(...)
        ChatOpenAI(model_name="gpt-4o").predict("Hi")
        return True
    except Exception:
        return False


def token_limit(doc, maximum=200000):
    """
    Check if a document has fewer tokens than a specified maximum.

    :param doc: The document (LangChain Document object) to check.
    :param maximum: The maximum number of tokens allowed.
    :return: True if within limit, otherwise False.
    """
    text = doc_to_text(doc)
    count = token_counter(text)
    print(count)
    return count <= maximum


def token_minimum(doc, minimum=2000):
    """
    Check if a document has more tokens than a specified minimum.

    :param doc: The document (LangChain Document object) to check.
    :param minimum: The minimum number of tokens allowed.
    :return: True if above minimum, otherwise False.
    """
    text = doc_to_text(doc)
    count = token_counter(text)
    return count >= minimum


def validate_api_key(model_name="gpt-4o-mini"):
    """
    Validate the API key by attempting a dummy call to the LLM.
    :param model_name: The model name to test with.
    :return: True if valid, else False.
    """
    try:
        # Changed call_as_llm(...) to predict(...)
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
    Create a chat model for summarization with token limit in mind.

    :param use_gpt_4: Whether to use GPT-4 or not.
    :return: A ChatOpenAI instance.
    """
    if use_gpt_4:
        return ChatOpenAI(temperature=0, max_tokens=500, model_name="gpt-4o")
    else:
        return ChatOpenAI(temperature=0, max_tokens=250, model_name="gpt-4o-mini")


def process_summarize_button(file_or_transcript, use_gpt_4, find_clusters, file=True):
    """
    Handle the summarization logic upon button click.

    :param file_or_transcript: The file path or in-memory text (e.g., from YouTube).
    :param use_gpt_4: Whether to use GPT-4 or not.
    :param find_clusters: Whether to find optimal clusters or not (experimental).
    :param file: Flag indicating if the input is file-based or not.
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
                num_chunks=10,
                map_prompts=initial_prompt_list,
                combine_prompts=final_prompt_list,
                use_gpt_4=use_gpt_4,
                find_clusters=find_clusters,
            )
        else:
            summary = doc_to_final_summary(
                doc,
                num_chunks=10,
                map_prompts=initial_prompt_list,
                combine_prompts=final_prompt_list,
                use_gpt_4=use_gpt_4,
            )

        st.markdown(summary, unsafe_allow_html=True)
        with open(f"summaries/{name}_summary.txt", "w") as f:
            f.write(summary)
        st.text(f" Summary saved to summaries/{name}_summary.txt")


def validate_doc_size(doc):
    """
    Check if doc size is within valid range.

    :param doc: Document to validate.
    :return: True if valid, otherwise False.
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
    Validate user input (file or transcript), check API key, and GPT-4 access.

    :param file_or_transcript: The file or transcript.
    :param use_gpt_4: Whether GPT-4 is requested.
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


def generate_answer(db=None, llm_model=None, hypothetical=False):
    """
    Generate an answer given the user's query from the input text input & DB.

    :param db: A loaded FAISS or other vector store.
    :param llm_model: The chat model to use.
    :param hypothetical: Flag for hypothetical Q&A.
    :return: (sys_message, sources) if successful, else None.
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
    Attempt to load embeddings from file, else create and save them.

    :param file_path: Path to the file for embedding creation/usage.
    :return: The loaded DB or None on failure.
    """
    with st.spinner("Loading chat embeddings..."):
        try:
            db = load_chat_embeddings(file_path)
            print("success")
        except RuntimeError:
            print("not found - creating new embeddings")
            create_and_save_chat_embeddings(file_path)
            db = load_chat_embeddings(file_path)
    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    return db


def load_dir_chat_embeddings(file_path):
    """
    Load directory-based embeddings created from multiple documents.

    :param file_path: Name or path of the file used to identify the index.
    :return: Loaded FAISS DB or None on failure.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = OpenAIEmbeddings()
    try:
        # Use FAISS.load_local with the updated signature.
        db = FAISS.load_local(
            folder_path="directory_embeddings", index_name=name, embeddings=embeddings
        )
        st.success("Embeddings loaded successfully.")
    except Exception:
        st.warning("Loading embeddings failed. Please try again.")
        return None

    return db

--------------------------------------------------------------------------------

Explanation of Changes:
1. Replaced “from langchain import FAISS” with “from langchain.vectorstores import FAISS.”
2. Switched from “.call_as_llm” to “.predict” when using ChatOpenAI.
3. Maintained all other logic and function signatures so the workflow remains the same.
4. Where relevant, added clarifying comments that reflect updated method names and imports in newer versions of LangChain.