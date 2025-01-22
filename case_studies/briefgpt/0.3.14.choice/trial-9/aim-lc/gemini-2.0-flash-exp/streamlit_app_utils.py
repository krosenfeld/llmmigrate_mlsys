
import os
import re
from io import StringIO
from typing import Any, List, Literal, Optional, Tuple, Union
import uuid
import warnings

import PyPDF2
import streamlit as st
from langchain_core.callbacks import CallbackManager, StdOutCallbackHandler
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_core.runnables.config import RunnableConfig
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from summary_utils import (
    doc_to_text,
    doc_to_final_summary,
    summary_prompt_creator,
    token_counter,
)

from my_prompts import file_combine, file_map, youtube_combine, youtube_map


def pdf_to_text(pdf_file: Any) -> bytes:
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


def check_gpt_4() -> bool:
    """
    Check if the user has access to GPT-4o.

    :return: True if the user has access to GPT-4o, False otherwise.
    """
    try:
        ChatOpenAI(model="gpt-4o").invoke("Hi")
        return True
    except Exception:
        return False


def token_limit(doc: Document, maximum: int = 200000) -> bool:
    """
    Check if a document has more tokens than a specified maximum.

    :param doc: The langchain Document object to check.
    :param maximum: The maximum number of tokens allowed.

    :return: True if the document has less than the maximum number of tokens, False otherwise.
    """
    text = doc_to_text(doc)
    count = token_counter(text)
    print(count)
    return count <= maximum


def token_minimum(doc: Document, minimum: int = 2000) -> bool:
    """
    Check if a document has more tokens than a specified minimum.

    :param doc: The langchain Document object to check.
    :param minimum: The minimum number of tokens allowed.

    :return: True if the document has more than the minimum number of tokens, False otherwise.
    """
    text = doc_to_text(doc)
    count = token_counter(text)
    return count >= minimum


def validate_api_key(model_name: str = "gpt-4o-mini") -> bool:
    """
    Validates the OpenAI API Key, and returns True if the API key is valid, False otherwise

    :param model_name: The model to validate for, defaults to "gpt-4o-mini"

    :return: True if the API key is valid, False otherwise
    """
    try:
        ChatOpenAI(model=model_name).invoke("Hi")
        print("API Key is valid")
        return True
    except Exception as e:
        print(e)
        st.warning("API key is invalid or OpenAI is having issues.")
        print("Invalid API key.")
        return False


def create_chat_model_for_summary(use_gpt_4: bool) -> BaseChatModel:
    """
    Create a chat model ensuring that the token limit of the overall summary is not exceeded - GPT-4 has a higher token limit.

    :param use_gpt_4: Whether to use GPT-4 or not.

    :return: A chat model.
    """
    if use_gpt_4:
        return ChatOpenAI(temperature=0, max_tokens=500, model="gpt-4o")
    else:
        return ChatOpenAI(temperature=0, max_tokens=250, model="gpt-4o-mini")


def process_summarize_button(
    file_or_transcript: Union[str, Document],
    use_gpt_4: bool,
    find_clusters: bool,
    file: bool = True,
) -> None:
    """
    Processes the summarize button, and displays the summary if input and doc size are valid

    :param file_or_transcript: The file uploaded by the user or the transcript from the YouTube URL
    :param use_gpt_4: Whether to use GPT-4 or not
    :param find_clusters: Whether to find optimal clusters or not, experimental
    :param file: Whether the input is a file or not, defaults to True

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

        summary = doc_to_final_summary(
            doc,
            10,
            initial_prompt_list,
            final_prompt_list,
            use_gpt_4,
            find_clusters,
        )

        st.markdown(summary, unsafe_allow_html=True)
        with open(f"summaries/{name}_summary.txt", "w") as f:
            f.write(summary)
        st.text(f" Summary saved to summaries/{name}_summary.txt")


def validate_doc_size(doc: Document) -> bool:
    """
    Validates the size of the document

    :param doc: doc to validate

    :return: True if the doc is valid, False otherwise
    """
    if not token_limit(doc, 800000):
        st.warning("File or transcript too big!")
        return False

    if not token_minimum(doc, 2000):
        st.warning("File or transcript too small!")
        return False
    return True


def validate_input(
    file_or_transcript: Union[str, Document, None], use_gpt_4: bool
) -> bool:
    """
    Validates the user input, and displays warnings if the input is invalid

    :param file_or_transcript: The file uploaded by the user or the YouTube URL entered by the user
    :param use_gpt_4: Whether the user wants to use GPT-4

    :return: True if the input is valid, False otherwise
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


def generate_answer(
    db: Optional[FAISS] = None,
    llm_model: Optional[BaseChatModel] = None,
    hypothetical: bool = False,
) -> Optional[Tuple[str, List[Document]]]:
    """
    Generates an answer based on the user's input

    :param db: The FAISS database to use for generating the answer
    :param llm_model: The chat model to use for generating the answer
    :param hypothetical: Whether to use hypothetical answer or not

    :return: The generated answer and sources, or None if no answer is generated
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
    return None


def load_db_from_file_and_create_if_not_exists(file_path: str) -> Optional[FAISS]:
    """
    Loads a FAISS database from a file path, and creates one if one doesn't exist.

    :param file_path: The path to the file containing the database

    :return: The FAISS database, or None if loading failed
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


def load_dir_chat_embeddings(file_path: str) -> Optional[FAISS]:
    """
    Loads a FAISS database from a directory embeddings folder.

    :param file_path: The path to the file containing the database

    :return: The FAISS database, or None if loading failed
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


def doc_loader(file_path: str, chunk_size: int = 1000) -> Document:
    """
    Loads a document from a file path, handles different file types.

    :param file_path: The path to the file containing the document
    :param chunk_size: The chunk size to use for splitting the document

    :return: The document
    """
    _, file_extension = os.path.splitext(file_path)
    if file_extension == ".pdf":
        with open(file_path, "rb") as f:
            text = pdf_to_text(f)
    else:
        with open(file_path, "r") as f:
            text = f.read().encode("utf-8")

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=200)
    chunks = text_splitter.split_text(text.decode("utf-8"))
    combined_text = "\n\n".join(chunks)
    return Document(page_content=combined_text, metadata={"source": file_path})


def create_and_save_chat_embeddings(file_path: str, chunk_size: int = 1000) -> None:
    """
    Creates and saves chat embeddings for a file, and saves them locally

    :param file_path: The path to the file containing the document
    :param chunk_size: The chunk size to use for splitting the document

    :return: None
    """
    doc = doc_loader(file_path, chunk_size)
    embeddings = OpenAIEmbeddings()
    name = os.path.split(file_path)[1].split(".")[0]
    db = FAISS.from_documents([doc], embeddings)
    db.save_local(folder_path="chat_embeddings", index_name=name)


def load_chat_embeddings(file_path: str) -> FAISS:
    """
    Loads chat embeddings from a file path

    :param file_path: The path to the file containing the embeddings

    :return: The FAISS database
    """
    embeddings = OpenAIEmbeddings()
    name = os.path.split(file_path)[1].split(".")[0]
    db = FAISS.load_local(
        folder_path="chat_embeddings", index_name=name, embeddings=embeddings
    )
    return db


def qa_from_db(
    query: str, db: FAISS, llm: BaseChatModel, hypothetical: bool = False
) -> Tuple[str, List[Document]]:
    """
    Generates a response from a FAISS database based on a query.

    :param query: The query to use for generating the response
    :param db: The FAISS database to use for generating the response
    :param llm: The chat model to use for generating the response
    :param hypothetical: Whether to use hypothetical answer or not

    :return: A tuple containing the response and sources
    """
    if hypothetical:
        response = _qa_from_db_with_hypothetical_answer(query, db, llm)
    else:
        response = _qa_from_db(query, db, llm)
    return response


def _qa_from_db_with_hypothetical_answer(
    query: str, db: FAISS, llm: BaseChatModel
) -> Tuple[str, List[Document]]:
    """
    Generates a response from a FAISS database based on a query using hypothetical answers.

    :param query: The query to use for generating the response
    :param db: The FAISS database to use for generating the response
    :param llm: The chat model to use for generating the response

    :return: A tuple containing the response and sources
    """
    hypothetical_answer_prompt = """You are an expert at answering questions based on documents.
    Please read the following question and generate a hypothetical answer.
    The hypothetical answer should not refer to any specific documents or sources.
    It should be a general answer to the question.
    Question: {question}
    Hypothetical Answer:
    """
    docs = db.similarity_search(query, k=4)
    hypothetical_answer = llm.invoke(
        hypothetical_answer_prompt.format(question=query)
    ).content
    final_prompt = f"""You are an expert at answering questions based on documents.
    Please answer the following question based on the documents given.
    If the documents do not contain the answer, please say that the answer cannot be found
    in the documents.
    Question: {query}
    Documents: {docs}
    Hypothetical Answer: {hypothetical_answer}
    Answer:
    """
    response = llm.invoke(final_prompt).content
    return response, docs


def _qa_from_db(query: str, db: FAISS, llm: BaseChatModel) -> Tuple[str, List[Document]]:
    """
    Generates a response from a FAISS database based on a query.

    :param query: The query to use for generating the response
    :param db: The FAISS database to use for generating the response
    :param llm: The chat model to use for generating the response

    :return: A tuple containing the response and sources
    """
    docs = db.similarity_search(query, k=4)
    final_prompt = f"""You are an expert at answering questions based on documents.
    Please answer the following question based on the documents given.
    If the documents do not contain the answer, please say that the answer cannot be found
    in the documents.
    Question: {query}
    Documents: {docs}
    Answer:
    """
    response = llm.invoke(final_prompt).content
    return response, docs
