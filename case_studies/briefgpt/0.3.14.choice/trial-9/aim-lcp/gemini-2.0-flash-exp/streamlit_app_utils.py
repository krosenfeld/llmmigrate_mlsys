
import os
import re
from io import StringIO
from typing import Any, List, Literal, Optional, Tuple, Union
import uuid

import PyPDF2
import streamlit as st
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import VectorStore
from langchain_text_splitters import TextSplitter
from langchain_text_splitters.character import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
)
from langchain_community.chat_models import ChatOpenAI
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from my_prompts import file_combine, file_map, youtube_combine, youtube_map
from summary_utils import doc_to_final_summary, doc_to_text, summary_prompt_creator, token_counter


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


def check_gpt_4(model_name="gpt-4o") -> bool:
    """
    Check if the user has access to GPT-4o.

    :param api_key: The user's OpenAI API key.

    :return: True if the user has access to GPT-4o, False otherwise.
    """
    try:
        ChatOpenAI(model_name=model_name).invoke("Hi")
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
    if count > maximum:
        return False
    return True


def token_minimum(doc: Document, minimum: int = 2000) -> bool:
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


def validate_api_key(model_name: str = "gpt-4o-mini") -> bool:
    try:
        ChatOpenAI(model_name=model_name).invoke("Hi")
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

    :param api_key: The OpenAI API key to use for the chat model.

    :param use_gpt_4: Whether to use GPT-4 or not.

    :return: A chat model.
    """
    if use_gpt_4:
        return ChatOpenAI(temperature=0, max_tokens=500, model_name="gpt-4o")
    else:
        return ChatOpenAI(temperature=0, max_tokens=250, model_name="gpt-4o-mini")


def process_summarize_button(
    file_or_transcript: Union[str, Document],
    use_gpt_4: bool,
    find_clusters: bool,
    file: bool = True,
) -> None:
    """
    Processes the summarize button, and displays the summary if input and doc size are valid

    :param file_or_transcript: The file uploaded by the user or the transcript from the YouTube URL

    :param api_key: The API key entered by the user

    :param use_gpt_4: Whether to use GPT-4 or not

    :param find_clusters: Whether to find optimal clusters or not, experimental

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
    file_or_transcript: Union[str, Document], use_gpt_4: bool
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
    db: Optional[VectorStore] = None,
    llm_model: Optional[BaseChatModel] = None,
    hypothetical: bool = False,
) -> Optional[Tuple[str, List[str]]]:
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


def load_db_from_file_and_create_if_not_exists(file_path: str) -> Optional[VectorStore]:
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


def load_dir_chat_embeddings(file_path: str) -> Optional[VectorStore]:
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


def doc_loader(file_path: str) -> Document:
    """
    Loads a document from a given file path.

    :param file_path: The path to the file to be loaded.

    :return: A langchain Document object.
    """
    head, tail = os.path.split(file_path)
    name = tail.split(".")[0]
    if file_path.endswith(".pdf"):
        with open(file_path, "rb") as f:
            text = pdf_to_text(f)
            metadata = {"source": name}
            return Document(page_content=text.decode("utf-8"), metadata=metadata)
    else:
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
            metadata = {"source": name}
            return Document(page_content=text, metadata=metadata)


def create_and_save_chat_embeddings(file_path: str) -> None:
    """
    Creates and saves chat embeddings for a given file path.

    :param file_path: The path to the file for which to create embeddings.

    :return: None
    """
    embeddings = OpenAIEmbeddings()
    db = create_chat_db(embeddings, file_path)
    head, tail = os.path.split(file_path)
    name = tail.split(".")[0]
    db.save_local(folder_path="directory_embeddings", index_name=name)


def load_chat_embeddings(file_path: str) -> FAISS:
    """
    Loads chat embeddings from a given file path.

    :param file_path: The path to the file from which to load embeddings.

    :return: A langchain FAISS object.
    """
    head, tail = os.path.split(file_path)
    name = tail.split(".")[0]
    embeddings = OpenAIEmbeddings()
    return FAISS.load_local(
        folder_path="directory_embeddings", index_name=name, embeddings=embeddings
    )


def create_chat_db(embeddings: Embeddings, file_path: str) -> FAISS:
    """
    Creates a chat database for a given file path.

    :param file_path: The path to the file for which to create the database.

    :return: A langchain FAISS object.
    """
    doc = doc_loader(file_path)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = text_splitter.split_text(doc.page_content)
    metadatas = [doc.metadata for _ in docs]
    ids = [str(uuid.uuid4()) for _ in docs]
    return FAISS.from_texts(texts=docs, embedding=embeddings, metadatas=metadatas, ids=ids)


def qa_from_db(
    query: str,
    db: VectorStore,
    llm_model: Optional[BaseChatModel],
    hypothetical: bool = False,
) -> Tuple[str, List[str]]:
    """
    Retrieves an answer to a query from a database using a chat model.

    :param query: The user's query.

    :param db: The langchain FAISS object.

    :param llm_model: The chat model to use.

    :param hypothetical: Whether to use hypothetical document embeddings or not, experimental

    :return: A tuple containing the system's response and the sources used.
    """
    if llm_model is None:
        llm_model = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)
    if hypothetical:
        docs = db.similarity_search(query, k=4)
    else:
        docs = db.similarity_search(query, k=4)
    sources = [doc.metadata["source"] for doc in docs]
    context = "\n\n".join([doc.page_content for doc in docs])
    prompt = f"""
    You are a helpful assistant that can answer questions based on the context provided.
    Use the following pieces of context to answer the question at the end.
    If you don't know the answer, just say that you don't know, don't try to make up an answer.
    
    Context:
    {context}
    
    Question: {query}
    
    Helpful Answer:
    """
    return llm_model.invoke(prompt).content, sources
