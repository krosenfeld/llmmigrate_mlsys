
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
from langchain_text_splitters import TextSplitter, RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.utils import get_from_dict_or_env

from my_prompts import file_map, file_combine, youtube_map, youtube_combine
from summary_utils import (
    doc_to_text,
    token_counter,
    summary_prompt_creator,
    doc_to_final_summary,
)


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

    :param api_key: The user's OpenAI API key.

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
    """Validates the OpenAI API key by attempting to call the specified model.

    Args:
        model_name: The name of the model to use for validation.

    Returns:
        True if the API key is valid, False otherwise.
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

    :param api_key: The OpenAI API key to use for the chat model.

    :param use_gpt_4: Whether to use GPT-4 or not.

    :return: A chat model.
    """
    if use_gpt_4:
        return ChatOpenAI(temperature=0, max_tokens=500, model="gpt-4o")
    else:
        return ChatOpenAI(temperature=0, max_tokens=250, model="gpt-4o-mini")


def process_summarize_button(
    file_or_transcript: Any,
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


def validate_input(file_or_transcript: Any, use_gpt_4: bool) -> bool:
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
    """Generates an answer based on the user message and the provided vector store.

    Args:
        db: The vector store to use for retrieval.
        llm_model: The language model to use for generating answers.
        hypothetical: Whether to generate a hypothetical answer.

    Returns:
        A tuple containing the system message and a list of source documents, or None if
        no answer is generated.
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


def load_db_from_file_and_create_if_not_exists(file_path: str) -> Optional[VectorStore]:
    """Loads a vector store from a file path, creating it if it doesn't exist.

    Args:
        file_path: The path to the file to load the embeddings from.

    Returns:
        The loaded vector store, or None if loading fails.
    """
    with st.spinner("Loading chat embeddings..."):
        try:
            db = _load_chat_embeddings(file_path)
            print("success")
        except RuntimeError:
            print("not found")
            _create_and_save_chat_embeddings(file_path)
            db = _load_chat_embeddings(file_path)
    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    return db


def load_dir_chat_embeddings(file_path: str) -> Optional[VectorStore]:
    """Loads a vector store from a directory path.

    Args:
        file_path: The path to the directory to load the embeddings from.

    Returns:
        The loaded vector store, or None if loading fails.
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


def _load_chat_embeddings(file_path: str) -> FAISS:
    """Loads chat embeddings from a file path.

    Args:
        file_path: The path to the file to load the embeddings from.

    Returns:
        The loaded vector store.
    """
    embeddings = OpenAIEmbeddings()
    name = os.path.split(file_path)[1].split(".")[0]
    try:
        db = FAISS.load_local(
            folder_path="chat_embeddings", index_name=name, embeddings=embeddings
        )
    except Exception as e:
        raise RuntimeError(f"Could not load embeddings {e}")
    return db


def _create_and_save_chat_embeddings(file_path: str) -> None:
    """Creates and saves chat embeddings for the given file.

    Args:
        file_path: The path to the file to create embeddings for.
    """
    embeddings = OpenAIEmbeddings()
    name = os.path.split(file_path)[1].split(".")[0]
    docs = doc_loader(file_path)
    db = FAISS.from_documents(docs, embeddings)
    db.save_local(folder_path="chat_embeddings", index_name=name)


def doc_loader(file_path: str) -> List[Document]:
    """Loads documents from a file path.

    Args:
        file_path: The path to the file to load documents from.

    Returns:
        A list of Document objects.
    """
    head, tail = os.path.split(file_path)
    name = tail.split(".")[0]
    ext = tail.split(".")[1]
    if ext == "txt":
        with open(file_path, "r") as f:
            text = f.read()
        docs = [Document(page_content=text, metadata={"source": name})]

    elif ext == "pdf":
        with open(file_path, "rb") as f:
            text = pdf_to_text(f)
        docs = [Document(page_content=text.decode("utf-8"), metadata={"source": name})]
    else:
        raise ValueError("File must be .txt or .pdf")
    return docs


def create_base_retry_decorator(
    error_types: List[Any], max_retries: int = 2
) -> Any:
    """
    Create a retry decorator for the given error types.

    Args:
        error_types: List of error types to retry on.
        max_retries: Maximum number of retries.

    Returns:
        A retry decorator.
    """
    from tenacity import (
        retry,
        stop_after_attempt,
        wait_exponential,
        retry_if_exception_type,
    )

    return retry(
        reraise=True,
        stop=stop_after_attempt(max_retries),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(tuple(error_types)),
    )

def create_text_splitter(
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        split_method: Literal["recursive", "character"] = "recursive",
        language: Optional[Language] = None,
    ) -> TextSplitter:
        """Creates a text splitter based on the provided parameters.

        Args:
            chunk_size: The size of each text chunk.
            chunk_overlap: The overlap between text chunks.
            split_method: The splitting method, either "recursive" or "character".
            language: The language to use for splitting, if using a recursive method.

        Returns:
            A text splitter instance.
        """
        if split_method == "recursive":
            if language is None:
                return RecursiveCharacterTextSplitter(
                    chunk_size=chunk_size, chunk_overlap=chunk_overlap
                )
            else:
                return RecursiveCharacterTextSplitter.from_language(
                    language, chunk_size=chunk_size, chunk_overlap=chunk_overlap
                )
        elif split_method == "character":
            return CharacterTextSplitter(
                chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
        else:
            raise ValueError(f"Invalid split method: {split_method}")


def qa_from_db(
    query: str,
    db: VectorStore,
    llm_model: Optional[BaseChatModel] = None,
    hypothetical: bool = False,
) -> Tuple[str, List[str]]:
    """Performs a question-answering task using a vector store and a language model.

    Args:
        query: The query string.
        db: The vector store to use for retrieval.
        llm_model: The language model to use for generating answers.
        hypothetical: Whether to generate a hypothetical answer.

    Returns:
        A tuple containing the system message and a list of source documents.
    """
    if llm_model is None:
        llm_model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    if hypothetical:
        docs = db.similarity_search(query, k=4)
    else:
        docs = db.similarity_search(query, k=4)
    context = [doc.page_content for doc in docs]
    sources = [doc.metadata["source"] for doc in docs]
    prompt = f"""Use the following context to answer the question at the end. If you can't find the answer in the context, say that you don't know.
    Context: {" ".join(context)}
    Question: {query}
    Answer:
    """
    sys_message = llm_model.invoke(prompt).content
    return sys_message, sources
