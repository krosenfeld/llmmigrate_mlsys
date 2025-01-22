Here is the refactored code to work with langchain version 0.3.14:

```python
import PyPDF2
from io import StringIO
from langchain.llm import ChatLLM, LLM_Meta
from langchain.embeddings import HuggingFaceEmbeddings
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

    :return: The text extracted from the PDF file.
    """
    with open(pdf_file, "rb") as f:
        pdf = PyPDF2.PdfFileReader(f)
        text = ""
        for page in pdf.pages:
            text += page.extractText()
        return text


def create_chat_llm(use_gpt4):
    """
    Create a ChatLLM instance based on the model specified.

    :param use_gpt4: Whether to use the GPT-4 model.
    :return: A ChatLLM instance.
    """
    if use_gpt4:
        llm = ChatLLM(LLM_Meta.GPT4)
    else:
        llm = ChatLLM(LLM_Meta.BASE)
    return llm


def process_input(file_or_transcript, use_gpt4):
    """
    Process the input file or transcript and create a doc.

    :param file_or_transcript: The file or transcript to process.
    :param use_gpt4: Whether to use the GPT-4 model.
    :return: A doc instance.
    """
    if file_or_transcript is None:
        st.warning("Please upload a file or enter a YouTube URL.")
        return None

    llm = create_chat_llm(use_gpt4)
    if file_or_transcript.startswith("https://"):
        # Process YouTube transcript
        transcript = file_or_transcript
        doc = doc_loader(transcript, llm)
    else:
        # Process file
        with open(file_or_transcript, "rb") as f:
            pdf = PyPDF2.PdfFileReader(f)
            text = ""
            for page in pdf.pages:
                text += page.extractText()
            doc = doc_loader(text, llm)

    return doc


def validate_doc_size(doc):
    """
    Validate the size of the document.

    :param doc: The document to validate.
    :return: True if the document is valid, False otherwise.
    """
    if not token_limit(doc, 800000):
        st.warning("File or transcript too big!")
        return False

    if not token_minimum(doc, 2000):
        st.warning("File or transcript too small!")
        return False
    return True


def process_doc(doc, use_gpt4, find_clusters=False):
    """
    Process the document and generate a summary.

    :param doc: The document to process.
    :param use_gpt4: Whether to use the GPT-4 model.
    :param find_clusters: Whether to find clusters in the document.
    :return: A summary of the document.
    """
    llm = create_chat_llm(use_gpt4)
    initial_prompt_list = summary_prompt_creator(file_map, "text", llm)
    final_prompt_list = summary_prompt_creator(file_combine, "text", llm)

    if find_clusters:
        summary = doc_to_final_summary(
            doc,
            10,
            initial_prompt_list,
            final_prompt_list,
            use_gpt4,
            find_clusters,
        )
    else:
        summary = doc_to_final_summary(doc, 10, initial_prompt_list, final_prompt_list, use_gpt4)

    return summary


def load_db_from_file_and_create_if_not_exists(file_path):
    """
    Load the chat embeddings from a file and create them if they don't exist.

    :param file_path: The path to the file.
    :return: A database instance.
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


def generate_answer(db, llm_model, hypothetical=False):
    """
    Generate an answer based on the user's input and the database.

    :param db: The database instance.
    :param llm_model: The LLM model to use.
    :param hypothetical: Whether the question is hypothetical.
    :return: An answer and sources.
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
        return None


def token_limit(doc, max_tokens):
    """
    Check if the document exceeds the maximum number of tokens.

    :param doc: The document to check.
    :param max_tokens: The maximum number of tokens allowed.
    :return: True if the document is within the limit, False otherwise.
    """
    return len(doc.split()) <= max_tokens


def token_minimum(doc, min_tokens):
    """
    Check if the document meets the minimum number of tokens.

    :param doc: The document to check.
    :param min_tokens: The minimum number of tokens required.
    :return: True if the document meets the minimum, False otherwise.
    """
    return len(doc.split()) >= min_tokens


def main():
    # Initialize LangChain
    langchain = LangChain()

    # Process input file or transcript
    file_or_transcript = "path/to/file.pdf"  # Replace with user input
    use_gpt4 = True  # Replace with user input
    doc = process_input(file_or_transcript, use_gpt4)

    if doc:
        # Validate document size
        if validate_doc_size(doc):
            # Process document and generate summary
            summary = process_doc(doc, use_gpt4)
            print(summary)

            # Load database from file
            db_file_path = "path/to/db.file"  # Replace with user input
            db = load_db_from_file_and_create_if_not_exists(db_file_path)

            if db:
                # Generate answer based on user's input and database
                llm_model = create_chat_llm(use_gpt4)
                hypothetical = False  # Replace with user input
                answer, sources = generate_answer(db, llm_model, hypothetical)
                print(answer)
                print(sources)


if __name__ == "__main__":
    main()