
import os

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores.faiss import FAISS
from langchain.llms.openai import OpenAI

from fuzzywuzzy import fuzz

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from my_prompts import chat_prompt, hypothetical_prompt

from summary_utils import (
    doc_loader,
    remove_special_tokens,
    directory_loader
)

# Ensure that NLTK resources are downloaded
nltk.download("stopwords")
nltk.download("punkt")


def create_and_save_directory_embeddings(directory_path: str, name: str) -> FAISS:
    """
    Create embeddings for all documents in a directory and save them locally.

    Args:
        directory_path (str): Path to the directory containing documents.
        name (str): Name for the FAISS index.

    Returns:
        FAISS: The FAISS vector store containing the embeddings.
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
    Create embeddings for a single chat document and save them locally.

    Args:
        file_path (str): Path to the chat document.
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
    Load a locally saved FAISS index.

    Args:
        file_path (str): Path to the chat document used during saving.

    Returns:
        FAISS: The FAISS vector store containing the embeddings.
    """
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = OpenAIEmbeddings()
    
    # Load the FAISS index locally
    db = FAISS.load_local(
        folder_path="embeddings", 
        index_name=name, 
        embeddings=embeddings
    )
    
    return db


def results_from_db(db: FAISS, question: str, num_results: int = 10) -> List[Any]:
    """
    Perform a similarity search in the FAISS vector store.

    Args:
        db (FAISS): The FAISS vector store.
        question (str): The query string.
        num_results (int, optional): Number of top results to retrieve. Defaults to 10.

    Returns:
        List[Any]: List of documents retrieved from the vector store.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question: str, results: List[Any], num_results: int = 5) -> List[Any]:
    """
    Rerank search results based on fuzzy matching scores.

    Args:
        question (str): The original query string.
        results (List[Any]): Initial list of retrieved documents.
        num_results (int, optional): Number of top results after reranking. Defaults to 5.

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

    # Sort based on fuzzy matching score in descending order
    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    
    # Extract the top `num_results` documents
    reranked = [result for score, result in scores_and_results[:num_results]]
    
    return reranked


def filter_stopwords(question: str) -> str:
    """
    Remove stopwords from the input question.

    Args:
        question (str): The original question string.

    Returns:
        str: The question string without stopwords.
    """
    words = word_tokenize(question)
    stop_words = set(stopwords.words("english"))
    filtered_words = [word for word in words if word.lower() not in stop_words]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(question: str, db: FAISS, llm_name: Union[str, OpenAI], hypothetical: bool = False) -> Tuple[str, str]:
    """
    Generate an answer to the question based on the embeddings in the FAISS vector store.

    Args:
        question (str): The user's question.
        db (FAISS): The FAISS vector store containing embeddings.
        llm_name (Union[str, OpenAI]): The LLM to use for generating the answer.
        hypothetical (bool, optional): Whether to use hypothetical embeddings. Defaults to False.

    Returns:
        Tuple[str, str]: The generated answer and formatted sources.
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
        message = (
            f"{chat_prompt} ---------- Context: {reranked_content} "
            f"-------- User Question: {question} ---------- Response:"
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
    Format the sources of the retrieved documents for display.

    Args:
        sources (List[Any]): List of retrieved documents.

    Returns:
        str: Formatted string of sources.
    """
    formatted_strings = []
    for doc in sources:
        source_name = os.path.basename(doc.metadata.get("source", "unknown"))
        source_content = doc.page_content.replace("\n", " ")  # Replace newlines with spaces
        formatted_string = (
            f"Source name: {source_name} | Source content: '{source_content}' - end of content"
        )
        formatted_strings.append(formatted_string)
    
    final_string = "\n\n\n".join(formatted_strings)
    return final_string


def create_llm(llm_name: Union[str, OpenAI]) -> OpenAI:
    """
    Create an instance of the OpenAI LLM.

    Args:
        llm_name (Union[str, OpenAI]): The model name or an existing OpenAI instance.

    Returns:
        OpenAI: An instance of the OpenAI LLM.
    """
    if isinstance(llm_name, str):
        llm = OpenAI(model_name=llm_name)
    else:
        llm = llm_name
    return llm


def hypothetical_document_embeddings(question: str, llm: OpenAI) -> str:
    """
    Generate hypothetical embeddings for a question using the LLM.

    Args:
        question (str): The user's question.
        llm (OpenAI): The LLM instance to use.

    Returns:
        str: The generated hypothetical answer.
    """
    message = f"{hypothetical_prompt} {question} :"
    output = llm(message)
    print("output: ", output)
    return output
