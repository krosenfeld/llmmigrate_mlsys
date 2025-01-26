
import os
from typing import Any, List, Tuple, Union

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import OpenAI

from fuzzywuzzy import fuzz

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from my_prompts import chat_prompt, hypothetical_prompt

from summary_utils import doc_loader, remove_special_tokens, directory_loader

# Ensure necessary NLTK data is downloaded
nltk.download("stopwords")
nltk.download("punkt")


def create_and_save_directory_embeddings(directory_path: str, name: str) -> FAISS:
    """
    Create embeddings for all documents in a directory and save them to a local FAISS index.

    Args:
        directory_path (str): The path to the directory containing documents.
        name (str): The name to assign to the FAISS index.

    Returns:
        FAISS: The FAISS vector store instance containing the embeddings.
    """
    embeddings = OpenAIEmbeddings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    
    # Load and split documents from the directory
    docs = directory_loader(directory_path)
    split_docs = splitter.split_documents(docs)
    
    # Remove special tokens from the split documents
    processed_split_docs = remove_special_tokens(split_docs)
    
    # Create FAISS vector store from the processed documents
    db = FAISS.from_documents(processed_split_docs, embeddings)
    
    # Save the FAISS index locally
    db.save_local(folder_path="directory_embeddings", index_name=name)
    
    return db


def create_and_save_chat_embeddings(file_path: str) -> None:
    """
    Create embeddings for a single chat document and save them to a local FAISS index.

    Args:
        file_path (str): The path to the chat document file.
    """
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = OpenAIEmbeddings()
    
    # Load and split the document
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    
    # Remove special tokens from the split documents
    processed_split_docs = remove_special_tokens(split_docs)
    
    # Create FAISS vector store from the processed documents
    db = FAISS.from_documents(processed_split_docs, embeddings)
    
    # Save the FAISS index locally
    db.save_local(folder_path="embeddings", index_name=name)


def load_chat_embeddings(file_path: str) -> FAISS:
    """
    Load a FAISS vector store from a local directory.

    Args:
        file_path (str): The path to the chat document file.

    Returns:
        FAISS: The loaded FAISS vector store instance.
    """
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = OpenAIEmbeddings()
    
    # Load the FAISS index from the local directory
    db = FAISS.load_local(
        folder_path="embeddings", index_name=name, embeddings=embeddings
    )
    
    return db


def results_from_db(db: FAISS, question: str, num_results: int = 10) -> List[Any]:
    """
    Retrieve similar documents from the FAISS vector store based on a query.

    Args:
        db (FAISS): The FAISS vector store instance.
        question (str): The user's query.
        num_results (int, optional): The number of top results to retrieve. Defaults to 10.

    Returns:
        List[Any]: A list of documents most similar to the query.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question: str, results: List[Any], num_results: int = 5) -> List[Any]:
    """
    Rerank search results based on fuzzy string matching to improve relevance.

    Args:
        question (str): The user's query.
        results (List[Any]): The initial list of search results.
        num_results (int, optional): The number of top reranked results to return. Defaults to 5.

    Returns:
        List[Any]: A reranked list of documents.
    """
    filtered_question = filter_stopwords(question)
    if not filtered_question:
        return results[-num_results:]
    
    scores_and_results = []
    for result in results:
        score = fuzz.partial_ratio(question, result.page_content)
        scores_and_results.append((score, result))

    # Sort results based on the fuzzy matching score in descending order
    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    
    # Extract the reranked documents
    reranked = [result for score, result in scores_and_results]

    return reranked[:num_results]


def filter_stopwords(question: str) -> str:
    """
    Remove English stopwords from the input question to enhance fuzzy matching.

    Args:
        question (str): The user's query.

    Returns:
        str: The query with stopwords removed.
    """
    words = word_tokenize(question)
    filtered_words = [word for word in words if word.lower() not in stopwords.words("english")]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(
    question: str, db: FAISS, llm_name: Union[str, OpenAI], hypothetical: bool
) -> Tuple[str, str]:
    """
    Generate an answer to a user's question using a FAISS vector store and an LLM.

    Args:
        question (str): The user's question.
        db (FAISS): The FAISS vector store instance.
        llm_name (Union[str, OpenAI]): The name of the LLM model or an OpenAI LLM instance.
        hypothetical (bool): Whether to use a hypothetical approach for generating embeddings.

    Returns:
        Tuple[str, str]: The generated answer and the formatted sources.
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

    # Determine the prompt based on whether the LLM is a string name or an instance
    if isinstance(llm_name, str):
        message = (
            f"{chat_prompt} ---------- Context: {reranked_content} -------- "
            f"User Question: {question} ---------- Response:"
        )
    else:
        message = (
            f"Answer the user question based on the context. Question: {question} "
            f"Context: {reranked_content[:2]} Answer:"
        )
    
    formatted_sources = source_formatter(reranked_results)
    output = llm(message)
    
    return output, formatted_sources


def source_formatter(sources: List[Any]) -> str:
    """
    Format the source documents for display or logging.

    Args:
        sources (List[Any]): The list of source documents.

    Returns:
        str: A formatted string containing the source names and their content.
    """
    formatted_strings = []
    for doc in sources:
        source_name = os.path.basename(doc.metadata.get("source", "unknown"))
        source_content = doc.page_content.replace("\n", " ")
        formatted_string = (
            f"Source name: {source_name} | "
            f"Source content: '{source_content}' - end of content"
        )
        formatted_strings.append(formatted_string)
    
    final_string = "\n\n\n".join(formatted_strings)
    return final_string


def create_llm(llm_name: Union[str, OpenAI]) -> OpenAI:
    """
    Instantiate an OpenAI LLM based on the provided name or return the instance.

    Args:
        llm_name (Union[str, OpenAI]): The name of the OpenAI model or an existing OpenAI instance.

    Returns:
        OpenAI: The instantiated OpenAI LLM.
    """
    if isinstance(llm_name, str):
        llm = OpenAI(model_name=llm_name)
    else:
        llm = llm_name
    return llm


def hypothetical_document_embeddings(question: str, llm: OpenAI) -> str:
    """
    Generate a hypothetical document embedding using the provided LLM.

    Args:
        question (str): The user's question.
        llm (OpenAI): The OpenAI LLM instance.

    Returns:
        str: The hypothetical answer generated by the LLM.
    """
    message = f"{hypothetical_prompt} {question} :"
    output = llm(message)
    print("output: ", output)
    return output
