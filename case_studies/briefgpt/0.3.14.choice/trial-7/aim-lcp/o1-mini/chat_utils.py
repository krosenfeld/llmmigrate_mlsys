
import os

from langchain_community.text_splitters import RecursiveCharacterTextSplitter
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai.llms import OpenAI

from fuzzywuzzy import fuzz

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from my_prompts import chat_prompt, hypothetical_prompt

from summary_utils import doc_loader, remove_special_tokens, directory_loader


# Ensure NLTK resources are downloaded
nltk.download("stopwords")
nltk.download("punkt")


def create_and_save_directory_embeddings(directory_path, name):
    """
    Creates embeddings for all documents in a directory and saves the FAISS index locally.

    Args:
        directory_path (str): Path to the directory containing documents.
        name (str): Name to assign to the FAISS index.

    Returns:
        FAISS: The FAISS vector store instance.
    """
    embeddings = OpenAIEmbeddings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    
    # Load documents from the directory
    docs = directory_loader(directory_path)
    
    # Split documents into smaller chunks
    split_docs = splitter.split_documents(docs)
    
    # Remove any special tokens from the document chunks
    processed_split_docs = remove_special_tokens(split_docs)
    
    # Create FAISS vector store from the processed documents
    db = FAISS.from_documents(processed_split_docs, embeddings)
    
    # Save the FAISS index locally
    db.save_local(folder_path="directory_embeddings", index_name=name)
    
    return db


def create_and_save_chat_embeddings(file_path):
    """
    Creates embeddings for a single chat document and saves the FAISS index locally.

    Args:
        file_path (str): Path to the chat document file.
    """
    # Extract the name for the index from the file path
    name = os.path.splitext(os.path.basename(file_path))[0]
    
    embeddings = OpenAIEmbeddings()
    doc = doc_loader(file_path)
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    
    # Split the single document into smaller chunks
    split_docs = splitter.split_documents(doc)
    
    # Remove any special tokens from the document chunks
    processed_split_docs = remove_special_tokens(split_docs)
    
    # Create FAISS vector store from the processed document
    db = FAISS.from_documents(processed_split_docs, embeddings)
    
    # Save the FAISS index locally
    db.save_local(folder_path="embeddings", index_name=name)


def load_chat_embeddings(file_path):
    """
    Loads a previously saved FAISS index from the local filesystem.

    Args:
        file_path (str): Path to the FAISS index file.

    Returns:
        FAISS: The loaded FAISS vector store instance.
    """
    # Extract the name for the index from the file path
    name = os.path.splitext(os.path.basename(file_path))[0]
    
    embeddings = OpenAIEmbeddings()
    
    # Load the FAISS index locally
    db = FAISS.load_local(
        folder_path="embeddings", index_name=name, embeddings=embeddings
    )
    
    return db


def results_from_db(db: FAISS, question: str, num_results: int = 10) -> List[Any]:
    """
    Performs a similarity search in the FAISS vector store.

    Args:
        db (FAISS): The FAISS vector store instance.
        question (str): The query text.
        num_results (int, optional): Number of top results to retrieve. Defaults to 10.

    Returns:
        List[Any]: List of documents similar to the query.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question: str, results: List[Any], num_results: int = 5) -> List[Any]:
    """
    Reranks search results based on fuzzy matching scores.

    Args:
        question (str): The original query text.
        results (List[Any]): List of initial search results.
        num_results (int, optional): Number of top reranked results to return. Defaults to 5.

    Returns:
        List[Any]: Reranked list of documents.
    """
    filtered_question = filter_stopwords(question)
    
    if filtered_question == "":
        return results[-5:]
    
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
    Removes stopwords from the input question.

    Args:
        question (str): The original question text.

    Returns:
        str: The question text without stopwords.
    """
    words = word_tokenize(question)
    filtered_words = [word for word in words if word not in stopwords.words("english")]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(question: str, db: FAISS, llm_name: Union[str, OpenAI], hypothetical: bool) -> Tuple[str, str]:
    """
    Retrieves answers from the database based on the query and generates a response using the LLM.

    Args:
        question (str): The user's question.
        db (FAISS): The FAISS vector store instance.
        llm_name (Union[str, OpenAI]): The LLM instance or its name.
        hypothetical (bool): Flag to determine if a hypothetical scenario is used.

    Returns:
        Tuple[str, str]: The LLM's answer and the formatted sources.
    """
    llm = create_llm(llm_name)
    
    if hypothetical:
        hypothetical_answer = hypothetical_document_embeddings(question, llm)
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
    output = llm(message)
    
    return output, formatted_sources


def source_formatter(sources: List[Any]) -> str:
    """
    Formats the sources of the retrieved documents for display.

    Args:
        sources (List[Any]): List of documents retrieved from the FAISS vector store.

    Returns:
        str: Formatted string containing source names and their contents.
    """
    formatted_strings = []
    
    for doc in sources:
        source_name = doc.metadata.get("source", "Unknown Source").split("\\")[-1]
        source_content = doc.page_content.replace("\n", " ")
        formatted_string = f"Source name: {source_name} | Source content: '{source_content}' - end of content"
        formatted_strings.append(formatted_string)
    
    final_string = "\n\n\n".join(formatted_strings)
    return final_string


def create_llm(llm_name: Union[str, OpenAI]) -> OpenAI:
    """
    Creates an LLM instance based on the provided name or returns the existing instance.

    Args:
        llm_name (Union[str, OpenAI]): The name of the LLM model or an existing LLM instance.

    Returns:
        OpenAI: The OpenAI LLM instance.
    """
    if not isinstance(llm_name, str):
        return llm_name
    else:
        llm = OpenAI(model_name=llm_name)
    return llm


def hypothetical_document_embeddings(question: str, llm: OpenAI) -> str:
    """
    Generates a hypothetical answer for the given question using the LLM.

    Args:
        question (str): The user's question.
        llm (OpenAI): The LLM instance.

    Returns:
        str: The hypothetical answer generated by the LLM.
    """
    message = f"{hypothetical_prompt} {question} :"
    output = llm(message)
    print("output: ", output)
    return output
