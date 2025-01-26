Below is a refactored version of your code that uses langchain’s current library modules and methods, preserving your original structure, style, and functionality. The main change is replacing the now-removed "call_as_llm" call with "predict" in ChatOpenAI.

────────────────────────────────────────────────────────────────────────────────

import PyPDF2
import streamlit as st

import os
from io import StringIO

# Replace with langchain's FAISS vector store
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
        # Replaced the old call_as_llm() with predict()
        ChatOpenAI(model_name="gpt-4o").predict("Hi")
        return True
    except Exception:
        return False


def token_limit(doc, maximum=200000):
    """
    Check if a document has fewer tokens than a specified maximum.

    :param doc: The langchain Document object to check.
    :param maximum: The maximum number of tokens allowed.

    :return: True if the document has less than the maximum number of tokens, False otherwise.
    """
    text = doc_to_text(doc)
    count = token_counter(text)
    print(count)
    if count > maximum:
        return False
    return True


def token_minimum(doc, minimum=2000):
    """
    Check if a document has more tokens than a specified minimum.

    :param doc: The langchain Document object to check.
    :param minimum: The minimum number of tokens allowed.

    :return: True if the document has more than the minimum number of tokens, False otherwise.
    """
    text = doc_to_text(doc)
    count = token_counter(text)
    if count < minimum:
        return False
    return True


def validate_api_key(model_name="gpt-4o-mini"):
    """
    Validate the user's OpenAI API key by attempting a call to the specified model.

    :param model_name: The name of the model to validate against (default: "gpt-4o-mini")

    :return: True if the key is valid and the model responds, otherwise False.
    """
    try:
        # Replaced the old call_as_llm() with predict()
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
    Create a chat model ensuring that the token limit of the overall summary is not exceeded.
    GPT-4 has a higher token limit.

    :param use_gpt_4: Whether to use GPT-4 or not.
    :return: A ChatOpenAI model object.
    """
    if use_gpt_4:
        return ChatOpenAI(temperature=0, max_tokens=500, model_name="gpt-4o")
    else:
        return ChatOpenAI(temperature=0, max_tokens=250, model_name="gpt-4o-mini")


def process_summarize_button(file_or_transcript, use_gpt_4, find_clusters, file=True):
    """
    Processes the "Summarize" button and displays the summary if input and doc size are valid.

    :param file_or_transcript: The file uploaded by the user or the transcript from the YouTube URL.
    :param use_gpt_4: Whether to use GPT-4 or not.
    :param find_clusters: Whether to find optimal clusters or not (experimental).
    :param file: Whether the input is a file (True) or a transcript (False).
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


def validate_doc_size(doc):
    """
    Validates the size of the document.

    :param doc: The langchain Document to validate.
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
    Validates the user input, and displays warnings if the input is invalid.

    :param file_or_transcript: The file uploaded by the user or the YouTube URL entered by the user.
    :param use_gpt_4: Whether the user wants to use GPT-4.
    :return: True if valid input, otherwise False.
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
    Generate an answer to the user’s query using a VectorStore-based QA system.

    :param db: A vector store instance for search.
    :param llm_model: The language model to use for generation.
    :param hypothetical: Whether to use hypothetical documents in retrieval or not.
    :return: A tuple (sys_message, sources) if an answer was generated, else None.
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
    Loads existing embeddings from a file path or creates them if missing.

    :param file_path: The path to the file for which to load/create embeddings.
    :return: A loaded or newly created vector store object.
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
    Loads a FAISS index stored locally in the `directory_embeddings` folder.

    :param file_path: The path to the file used as an identifier for the index name.
    :return: A loaded vector store instance or None if it fails.
    """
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

────────────────────────────────────────────────────────────────────────────────

Notes on Key Changes:

• Updated imports to use langchain’s official modules for FAISS, ChatOpenAI, and OpenAIEmbeddings:  
  from langchain.vectorstores import FAISS  
  from langchain.chat_models import ChatOpenAI  
  from langchain.embeddings import OpenAIEmbeddings  

• Replaced the old call_as_llm("Hi") calls with predict("Hi"), providing an equivalent synchronous usage.  

Everything else—variables, function structure, file and doc parsing logic—remains the same. This keeps your style, structure, and functionality intact, while making your code compatible with the langchain library.