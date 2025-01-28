
import os
from typing import List, Tuple, Union

from langchain_community.text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAI
from langchain_core.documents import Document
from langchain_core.language_models import BaseLLM

from fuzzywuzzy import fuzz

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from my_prompts import chat_prompt, hypothetical_prompt
from summary_utils import doc_loader, remove_special_tokens, directory_loader


nltk.download("stopwords")
nltk.download("punkt")


def create_and_save_directory_embeddings(
    directory_path: str, name: str
) -> FAISS:
    """Creates embeddings for documents in a directory and saves them locally.

    Args:
        directory_path: Path to the directory containing documents.
        name: Name of the index to be saved.

    Returns:
        FAISS: The FAISS vector store.
    """
    embeddings = OpenAIEmbeddings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = directory_loader(directory_path)
    split_docs = splitter.split_documents(docs)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="directory_embeddings", index_name=name)
    return db


def create_and_save_chat_embeddings(file_path: str) -> None:
    """Creates embeddings for a chat document and saves them locally.

    Args:
        file_path: Path to the chat document.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = OpenAIEmbeddings()
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="embeddings", index_name=name)


def load_chat_embeddings(file_path: str) -> FAISS:
    """Loads chat embeddings from local storage.

    Args:
        file_path: Path to the chat document.

    Returns:
        FAISS: The FAISS vector store.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = OpenAIEmbeddings()
    db = FAISS.load_local(
        folder_path="embeddings", index_name=name, embeddings=embeddings
    )
    return db


def results_from_db(db: FAISS, question: str, num_results: int = 10) -> List[Document]:
    """Searches for similar documents in the vector store.

    Args:
        db: The FAISS vector store.
        question: The query string.
        num_results: Number of results to return.

    Returns:
        List[Document]: List of similar documents.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(
    question: str, results: List[Document], num_results: int = 5
) -> List[Document]:
    """Reranks search results using fuzzy matching.

    Args:
        question: The query string.
        results: List of documents to rerank.
        num_results: Number of results to return.

    Returns:
        List[Document]: Reranked list of documents.
    """
    filtered_question = filter_stopwords(question)
    if filtered_question == "":
        return results[-num_results:]
    scores_and_results = []
    for result in results:
        score = fuzz.partial_ratio(question, result.page_content)
        scores_and_results.append((score, result))

    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    reranked = [result for _, result in scores_and_results]

    return reranked[:num_results]


def filter_stopwords(question: str) -> str:
    """Filters out stop words from a question.

    Args:
        question: The input question string.

    Returns:
        str: The question string with stop words removed.
    """
    words = word_tokenize(question)
    filtered_words = [word for word in words if word not in stopwords.words("english")]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(
    question: str,
    db: FAISS,
    llm_name: Union[str, BaseLLM],
    hypothetical: bool,
) -> Tuple[str, str]:
    """Generates an answer to a question using a vector store and a language model.

    Args:
        question: The user's question.
        db: The FAISS vector store.
        llm_name: The name of the language model or a BaseLLM object.
        hypothetical: Whether to use hypothetical document embeddings.

    Returns:
         Tuple[str, str]: The answer and formatted sources.
    """
    llm = create_llm(llm_name)
    if hypothetical:
        hypothetical_llm = create_llm(llm_name)
        hypothetical_answer = hypothetical_document_embeddings(
            question, hypothetical_llm
        )
        results = results_from_db(db, hypothetical_answer)
    else:
        results = results_from_db(db, question)
    reranked_results = rerank_fuzzy_matching(question, results)
    reranked_content = [result.page_content for result in reranked_results]

    if isinstance(llm_name, str):
        message = f"{chat_prompt} ---------- Context: {reranked_content} -------- User Question: {question} ---------- Response:"
    else:
        message = f"Answer the user question based on the context. Question: {question} Context: {reranked_content[:2]} Answer:"

    formatted_sources = source_formatter(reranked_results)
    output = llm.invoke(message)
    return output, formatted_sources


def source_formatter(sources: List[Document]) -> str:
    """Formats the sources into a string.

    Args:
        sources: List of source documents.

    Returns:
        str: Formatted source string.
    """
    formatted_strings = []
    for doc in sources:
        source_name = doc.metadata["source"].split("\\")[-1]
        source_content = doc.page_content.replace("\n", " ")
        formatted_string = f"Source name: {source_name} | Source content: '{source_content}' - end of content"
        formatted_strings.append(formatted_string)
    final_string = "\n\n\n".join(formatted_strings)
    return final_string


def create_llm(llm_name: Union[str, BaseLLM]) -> BaseLLM:
    """Creates a language model instance.

    Args:
        llm_name: The name of the language model or a BaseLLM object.

    Returns:
        BaseLLM: The language model instance.
    """
    if isinstance(llm_name, str):
        llm = OpenAI(model_name=llm_name)
        return llm
    else:
        return llm_name


def hypothetical_document_embeddings(question: str, llm: BaseLLM) -> str:
    """Generates a hypothetical document embedding using a language model.

    Args:
        question: The user's question.
        llm: The language model.

    Returns:
        str: The generated hypothetical document embedding.
    """
    message = f"{hypothetical_prompt} {question} :"
    output = llm.invoke(message)
    print("output: ", output)
    return output
