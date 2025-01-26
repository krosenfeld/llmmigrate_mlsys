Below is a version of your code refactored to align with the current langchain library. The overall style, functionality, and structure have been maintained, while method calls and imports have been updated for compatibility.

--------------------------------------------------------------------------------
REFACTORED CODE
--------------------------------------------------------------------------------

import os
import PyPDF2
import streamlit as st

from io import StringIO

# Updated langchain imports:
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
    Check if the user has access to GPT-4o by attempting an API call.
    """
    try:
        # Replaced .call_as_llm("Hi") with .predict("Hi")
        ChatOpenAI(model_name="gpt-4o").predict("Hi")
        return True
    except Exception:
        return False


def token_limit(doc, maximum=200000):
    """
    Check whether a document has fewer tokens than the specified maximum.

    :param doc: The langchain Document object to check.
    :param maximum: The maximum token limit.
    :return: True if within limit, False otherwise.
    """
    text = doc_to_text(doc)
    count = token_counter(text)
    print(count)
    return count <= maximum


def token_minimum(doc, minimum=2000):
    """
    Check whether a document has more tokens than the specified minimum.

    :param doc: The langchain Document object to check.
    :param minimum: The minimum token requirement.
    :return: True if above minimum, False otherwise.
    """
    text = doc_to_text(doc)
    count = token_counter(text)
    return count >= minimum


def validate_api_key(model_name="gpt-4o-mini"):
    """
    Simple validation check attempting to make a minimal model call.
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
    Create a ChatOpenAI model for summaries, adjusting tokens if GPT-4 is selected.
    """
    if use_gpt_4:
        return ChatOpenAI(temperature=0, max_tokens=500, model_name="gpt-4o")
    else:
        return ChatOpenAI(temperature=0, max_tokens=250, model_name="gpt-4o-mini")


def process_summarize_button(file_or_transcript, use_gpt_4, find_clusters, file=True):
    """
    Process the Summarize button click: load doc, create summary, and store it.

    :param file_or_transcript: Filename or raw transcript text.
    :param use_gpt_4: Boolean indicating GPT-4 usage.
    :param find_clusters: Experimental feature for more granular chunking.
    :param file: Indicates if input is a file vs. raw transcript text.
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
            # Arbitrary naming if text-based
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
                doc,
                10,
                initial_prompt_list,
                final_prompt_list,
                use_gpt_4,
            )

        st.markdown(summary, unsafe_allow_html=True)
        with open(f"summaries/{name}_summary.txt", "w") as f:
            f.write(summary)
        st.text(f" Summary saved to summaries/{name}_summary.txt")


def validate_doc_size(doc):
    """
    Ensure the doc meets min and max token requirements.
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
    Ensure user provided content and valid keys, plus GPT-4 checks if requested.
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
    Generate an answer to the user's message from an existing embedding DB.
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
    Attempts to load pre-saved chat embeddings; if not found, creates & saves them.
    """
    with st.spinner("Loading chat embeddings..."):
        try:
            db = load_chat_embeddings(file_path)
            print("success")
        except RuntimeError:
            print("not found, creating embeddings...")
            create_and_save_chat_embeddings(file_path)
            db = load_chat_embeddings(file_path)
    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    return db


def load_dir_chat_embeddings(file_path):
    """
    Load embeddings from local directory using FAISS.load_local().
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

--------------------------------------------------------------------------------
Explanation of Key Changes:
--------------------------------------------------------------------------------
1. Imports:  
   • "from langchain.vectorstores import FAISS" replaces the deprecated "from langchain import FAISS."  
   • "from langchain.embeddings import OpenAIEmbeddings" is used instead of older or custom embedding import paths.  
   • "from langchain.chat_models import ChatOpenAI" is used for LLM calls.  

2. Replacing .call_as_llm(...) with .predict(...):  
   In recent versions of langchain, the ChatOpenAI class supports .predict(...) to submit a prompt and receive a string response.  

3. Minor Adjustments:  
   • The rest of the code is structurally the same: summarizing documents, validating token counts, saving embeddings, etc.  
   • The model names "gpt-4o" or "gpt-4o-mini" are kept to match your custom usage. They are not official OpenAI model names, but the code remains consistent with your original logic.  

4. Overall Functionality:  
   • Checks for GPT-4 usage remain.  
   • Summaries, token limits, and file interactions remain identical in logic.  
   • Database loading via FAISS and local embeddings remain the same in flow.  

This updated version should work correctly with the modern langchain library while keeping the rest of your application’s workflow and style intact.