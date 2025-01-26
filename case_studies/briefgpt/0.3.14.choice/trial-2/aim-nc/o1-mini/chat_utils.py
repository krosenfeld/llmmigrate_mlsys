
import os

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

# Ensure NLTK resources are downloaded
nltk.download("stopwords")
nltk.download("punkt")


def create_and_save_directory_embeddings(directory_path, name):
    """
    Creates embeddings for all documents in a directory and saves the FAISS index locally.

    Args:
        directory_path (str): Path to the directory containing documents.
        name (str): Name for the FAISS index.
    
    Returns:
        FAISS: The FAISS vector store containing the embeddings.
    """
    embeddings = OpenAIEmbeddings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = directory_loader(directory_path)
    split_docs = splitter.split_documents(docs)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="directory_embeddings", index_name=name)
    return db


def create_and_save_chat_embeddings(file_path):
    """
    Creates embeddings for a single chat document and saves the FAISS index locally.

    Args:
        file_path (str): Path to the chat document file.
    """
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = OpenAIEmbeddings()
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="embeddings", index_name=name)


def load_chat_embeddings(file_path):
    """
    Loads a locally saved FAISS index for a given chat document.

    Args:
        file_path (str): Path to the chat document file.
    
    Returns:
        FAISS: The loaded FAISS vector store.
    """
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = OpenAIEmbeddings()
    db = FAISS.load_local(folder_path="embeddings", index_name=name, embeddings=embeddings)
    return db


def results_from_db(db: FAISS, question, num_results=10):
    """
    Performs a similarity search on the FAISS vector store.

    Args:
        db (FAISS): The FAISS vector store.
        question (str): The query string.
        num_results (int): Number of top results to retrieve.
    
    Returns:
        List[Document]: List of top matching documents.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question, results, num_results=5):
    """
    Re-ranks the search results using fuzzy matching.

    Args:
        question (str): The original query string.
        results (List[Document]): List of search results to rerank.
        num_results (int): Number of top reranked results to return.
    
    Returns:
        List[Document]: List of reranked documents.
    """
    filtered_question = filter_stopwords(question)
    if not filtered_question:
        # If the filtered question is empty, return the last few results
        return results[-num_results:]
    
    scores_and_results = []
    for result in results:
        score = fuzz.partial_ratio(filtered_question, result.page_content)
        scores_and_results.append((score, result))

    # Sort results based on the fuzzy score in descending order
    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    reranked = [result for score, result in scores_and_results]

    return reranked[:num_results]


def filter_stopwords(text):
    """
    Removes English stopwords from the input text.

    Args:
        text (str): The input string.
    
    Returns:
        str: The text after removing stopwords.
    """
    words = word_tokenize(text)
    filtered_words = [word for word in words if word.lower() not in stopwords.words("english")]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(question, db, llm_name, hypothetical):
    """
    Generates an answer to the question based on the provided FAISS vector store.

    Args:
        question (str): The user's question.
        db (FAISS): The FAISS vector store containing document embeddings.
        llm_name (str or OpenAI): The name of the LLM model or an OpenAI instance.
        hypothetical (bool): Flag to determine if a hypothetical answer is needed.
    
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

    if not isinstance(llm_name, str):
        # If llm_name is not a string, assume it's an LLM instance
        message = (
            f"Answer the user question based on the context. "
            f"Question: {question} "
            f"Context: {reranked_content[:2]} "
            f"Answer:"
        )
    else:
        # If llm_name is a string, use predefined prompt
        message = (
            f"{chat_prompt} ---------- Context: {reranked_content} "
            f"-------- User Question: {question} ---------- Response:"
        )
    
    formatted_sources = source_formatter(reranked_results)
    output = llm(message)
    return output, formatted_sources


def source_formatter(sources):
    """
    Formats the source documents for display.

    Args:
        sources (List[Document]): List of source documents.
    
    Returns:
        str: Formatted string containing source information.
    """
    formatted_strings = []
    for doc in sources:
        source_name = os.path.basename(doc.metadata["source"])
        source_content = doc.page_content.replace("\n", " ")
        formatted_string = (
            f"Source name: {source_name} | Source content: '{source_content}' - end of content"
        )
        formatted_strings.append(formatted_string)
    final_string = "\n\n\n".join(formatted_strings)
    return final_string


def create_llm(llm_name):
    """
    Initializes the LLM based on the provided name or returns the existing instance.

    Args:
        llm_name (str or OpenAI): The name of the LLM model or an OpenAI instance.
    
    Returns:
        OpenAI: An instance of the OpenAI LLM.
    """
    if not isinstance(llm_name, str):
        return llm_name
    else:
        llm = OpenAI(model_name=llm_name)
    return llm


def hypothetical_document_embeddings(question, llm):
    """
    Generates a hypothetical answer using the provided LLM.

    Args:
        question (str): The user's question.
        llm (OpenAI): The LLM instance to generate the answer.
    
    Returns:
        str: The generated hypothetical answer.
    """
    message = f"{hypothetical_prompt} {question} :"
    output = llm(message)
    print("output: ", output)
    return output
