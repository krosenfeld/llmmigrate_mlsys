
import os
from pathlib import Path
from typing import Any, List, Tuple, Union

from langchain_text_splitters.character import RecursiveCharacterTextSplitter
from langchain_community.embeddings.openai import OpenAIEmbeddings
from langchain_community.vectorstores.faiss import FAISS
from langchain_community.chat_models.openai import ChatOpenAI

from fuzzywuzzy import fuzz

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from my_prompts import chat_prompt, hypothetical_prompt
from summary_utils import doc_loader, remove_special_tokens, directory_loader

# Download necessary NLTK data
nltk.download("stopwords")
nltk.download("punkt")


def create_and_save_directory_embeddings(directory_path: str, name: str) -> FAISS:
    """
    Create embeddings from a directory of documents and save them locally.

    Args:
        directory_path (str): Path to the directory containing documents.
        name (str): Name for the FAISS index.

    Returns:
        FAISS: The created FAISS vector store.
    """
    embeddings = OpenAIEmbeddings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    
    # Load documents from the directory
    docs = directory_loader(directory_path)
    
    # Split documents into chunks
    split_docs = splitter.split_documents(docs)
    
    # Remove special tokens from the split documents
    processed_split_docs = remove_special_tokens(split_docs)
    
    # Create FAISS vector store from documents
    db = FAISS.from_documents(processed_split_docs, embeddings)
    
    # Save the FAISS index locally
    db.save_local(folder_path="directory_embeddings", index_name=name)
    
    return db


def create_and_save_chat_embeddings(file_path: str) -> None:
    """
    Create embeddings from a single document and save them locally.

    Args:
        file_path (str): Path to the document file.
    """
    name = Path(file_path).stem
    embeddings = OpenAIEmbeddings()
    doc = doc_loader(file_path)
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    
    # Split the document into chunks
    split_docs = splitter.split_documents([doc])
    
    # Remove special tokens from the split documents
    processed_split_docs = remove_special_tokens(split_docs)
    
    # Create FAISS vector store from documents
    db = FAISS.from_documents(processed_split_docs, embeddings)
    
    # Save the FAISS index locally
    db.save_local(folder_path="embeddings", index_name=name)


def load_chat_embeddings(file_path: str) -> FAISS:
    """
    Load a FAISS vector store from a local directory.

    Args:
        file_path (str): Path to the document file used to create the FAISS index.

    Returns:
        FAISS: The loaded FAISS vector store.
    """
    name = Path(file_path).stem
    embeddings = OpenAIEmbeddings()
    
    # Load the FAISS index locally
    db = FAISS.load_local(
        folder_path="embeddings", index_name=name, embeddings=embeddings
    )
    
    return db


def results_from_db(db: FAISS, question: str, num_results: int = 10) -> List[Any]:
    """
    Perform a similarity search on the FAISS vector store.

    Args:
        db (FAISS): The FAISS vector store.
        question (str): The query string.
        num_results (int, optional): Number of top results to return. Defaults to 10.

    Returns:
        List[Any]: List of documents most similar to the query.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question: str, results: List[Any], num_results: int = 5) -> List[Any]:
    """
    Rerank search results based on fuzzy string matching.

    Args:
        question (str): The original query string.
        results (List[Any]): List of documents to rerank.
        num_results (int, optional): Number of top reranked results to return. Defaults to 5.

    Returns:
        List[Any]: Reranked list of documents.
    """
    filtered_question = filter_stopwords(question)
    if not filtered_question:
        return results[-num_results:]
    
    scores_and_results = []
    for result in results:
        score = fuzz.partial_ratio(question, result.page_content)
        scores_and_results.append((score, result))

    # Sort results based on fuzzy score in descending order
    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    
    # Extract the reranked documents
    reranked = [result for score, result in scores_and_results]

    return reranked[:num_results]


def filter_stopwords(question: str) -> str:
    """
    Remove English stopwords from the question.

    Args:
        question (str): The original query string.

    Returns:
        str: The query string without stopwords.
    """
    words = word_tokenize(question)
    stop_words = set(stopwords.words("english"))
    filtered_words = [word for word in words if word.lower() not in stop_words]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(
    question: str,
    db: FAISS,
    llm_name: Union[str, ChatOpenAI],
    hypothetical: bool = False
) -> Tuple[str, str]:
    """
    Generate an answer to a question using the FAISS vector store and an LLM.

    Args:
        question (str): The user's question.
        db (FAISS): The FAISS vector store.
        llm_name (Union[str, ChatOpenAI]): The name of the LLM model or a pre-initialized ChatOpenAI instance.
        hypothetical (bool, optional): Whether to use a hypothetical embedding. Defaults to False.

    Returns:
        Tuple[str, str]: The answer generated by the LLM and the formatted sources.
    """
    llm = create_llm(llm_name)
    
    if hypothetical:
        hypothetical_llm = create_llm(llm_name)
        hypothetical_answer = hypothetical_document_embeddings(question, hypothetical_llm)
        results = results_from_db(db, hypothetical_answer)
    else:
        results = results_from_db(db, question)
    
    reranked_results = rerank_fuzzy_matching(question, results)
    reranked_content = [result.page_content for result in reranked_results]

    if isinstance(llm_name, str):
        message = (
            f"{chat_prompt} ---------- Context: {reranked_content} -------- "
            f"User Question: {question} ---------- Response:"
        )
    else:
        message = (
            f"Answer the user question based on the context. "
            f"Question: {question} Context: {reranked_content[:2]} Answer:"
        )
    
    formatted_sources = source_formatter(reranked_results)
    output = llm(message)
    
    return output, formatted_sources


def source_formatter(sources: List[Any]) -> str:
    """
    Format the sources of the retrieved documents for display.

    Args:
        sources (List[Any]): List of documents retrieved from the FAISS vector store.

    Returns:
        str: Formatted string containing source names and contents.
    """
    formatted_strings = []
    for doc in sources:
        source_path = doc.metadata.get("source", "")
        source_name = Path(source_path).name
        source_content = doc.page_content.replace("\n", " ")
        formatted_string = (
            f"Source name: {source_name} | Source content: '{source_content}' - end of content"
        )
        formatted_strings.append(formatted_string)
    
    final_string = "\n\n\n".join(formatted_strings)
    return final_string


def create_llm(llm_name: Union[str, ChatOpenAI]) -> ChatOpenAI:
    """
    Initialize the ChatOpenAI LLM.

    Args:
        llm_name (Union[str, ChatOpenAI]): The name of the LLM model or a pre-initialized ChatOpenAI instance.

    Returns:
        ChatOpenAI: An instance of the ChatOpenAI LLM.
    """
    if isinstance(llm_name, str):
        llm = ChatOpenAI(model_name=llm_name)
        return llm
    elif isinstance(llm_name, ChatOpenAI):
        return llm_name
    else:
        raise ValueError("llm_name must be a string or an instance of ChatOpenAI.")


def hypothetical_document_embeddings(question: str, llm: ChatOpenAI) -> str:
    """
    Generate hypothetical embeddings using the LLM.

    Args:
        question (str): The user's question.
        llm (ChatOpenAI): The LLM instance.

    Returns:
        str: The generated hypothetical embedding.
    """
    message = f"{hypothetical_prompt} {question} :"
    output = llm(message)
    print("output: ", output)
    return output
