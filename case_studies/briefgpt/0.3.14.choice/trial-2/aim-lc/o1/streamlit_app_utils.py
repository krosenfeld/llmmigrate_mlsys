Below is the refactored code demonstrating compatibility with the updated library layout and APIs. The main changes are:  
• Updating imports to match the new package structure (FAISS, ChatOpenAI, and OpenAIEmbeddings).  
• Replacing deprecated calls to .call_as_llm(...) with .predict(...).  

--------------------------------------------------------------------------------

import os
import PyPDF2
import streamlit as st

from io import StringIO

# Updated imports for the new package structure
from langchain_community.vectorstores import FAISS
from langchain_community.chat_models.openai import ChatOpenAI
from langchain_community.embeddings.openai import OpenAIEmbeddings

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
        # Replaced .call_as_llm(...) with .predict(...)
        ChatOpenAI(model_name="gpt-4o").predict("Hi")
        return True
    except Exception:
        return False


def token_limit(doc, maximum=200000):
    """
    Check if a document has more tokens than a specified maximum.
    :param doc: The Document object to check.
    :param maximum: The maximum number of tokens allowed.
    :return: True if the document has fewer than the maximum tokens, False otherwise.
    """
    text = doc_to_text(doc)
    count = token_counter(text)
    print(count)
    return count <= maximum


def token_minimum(doc, minimum=2000):
    """
    Check if a document has at least a specified minimum number of tokens.
    :param doc: The Document object to check.
    :param minimum: The minimum number of tokens allowed.
    :return: True if the document exceeds the minimum number of tokens, False otherwise.
    """
    text = doc_to_text(doc)
    count = token_counter(text)
    return count >= minimum


def validate_api_key(model_name="gpt-4o-mini"):
    """
    Validate the API key by attempting a simple call.
    :param model_name: The model name to test.
    :return: True if successful, otherwise False.
    """
    try:
        # Replaced .call_as_llm(...) with .predict(...)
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
    Create a chat model, adjusting max_tokens for GPT-4 if used.
    :param use_gpt_4: Whether to use GPT-4 or not.
    :return: A ChatOpenAI instance.
    """
    if use_gpt_4:
        return ChatOpenAI(temperature=0, max_tokens=500, model_name="gpt-4o")
    else:
        return ChatOpenAI(temperature=0, max_tokens=250, model_name="gpt-4o-mini")


def process_summarize_button(file_or_transcript, use_gpt_4, find_clusters, file=True):
    """
    Processes the summarize button, and displays the summary if input and doc size are valid.
    :param file_or_transcript: The file path or the transcript text.
    :param use_gpt_4: Whether to use GPT-4 or not.
    :param find_clusters: Whether to find optimal clusters or not (experimental).
    :param file: True if processing a file, False if processing a transcript string.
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
    :param doc: The Document to validate.
    :return: True if the doc is valid, False otherwise.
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
    Validates user input and displays warnings if the input is invalid.
    :param file_or_transcript: File path or transcript string.
    :param use_gpt_4: Whether GPT-4 usage is requested.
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
    Generate an answer for the user's question using a QA system over the loaded DB.
    :param db: The vectorstore (FAISS) instance with embeddings.
    :param llm_model: The ChatOpenAI instance used for generating answers.
    :param hypothetical: If True, generate hypothetical answers.
    :return: The system's answer and any source documents used.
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
    Load the embeddings from file if they exist, otherwise create and save them.
    :param file_path: The file path for which to load or create embeddings.
    :return: The loaded FAISS vectorstore.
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
    Load embeddings for a directory-based reference, from a local FAISS store.
    :param file_path: The path to the file within the directory.
    :return: The FAISS vectorstore if successful, None otherwise.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = OpenAIEmbeddings()
    try:
        # You may need to set allow_dangerous_deserialization=True if your environment
        # requires it for reading pickle files. Adjust as needed.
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


# End of refactored code.