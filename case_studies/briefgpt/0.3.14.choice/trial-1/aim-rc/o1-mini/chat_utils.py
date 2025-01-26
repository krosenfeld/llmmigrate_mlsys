
import os

from langchain_community.text_splitters.character import RecursiveCharacterTextSplitter
from langchain_community.embeddings.openai import OpenAIEmbeddings
from langchain_community.vectorstores.faiss import FAISS
from langchain_community.chat_models.openai import ChatOpenAI

from fuzzywuzzy import fuzz

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from my_prompts import chat_prompt, hypothetical_prompt

from summary_utils import doc_loader, remove_special_tokens, directory_loader


nltk.download("stopwords")
nltk.download("punkt")


def create_and_save_directory_embeddings(directory_path, name):
    """
    Creates embeddings for all documents in a directory and saves the FAISS index locally.

    Args:
        directory_path (str): Path to the directory containing documents.
        name (str): Name for the FAISS index file.

    Returns:
        FAISS: The created FAISS vector store.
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
    Creates embeddings for a single document and saves the FAISS index locally.

    Args:
        file_path (str): Path to the document file.
    """
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = OpenAIEmbeddings()
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents([doc])  # Ensure it's a list
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="embeddings", index_name=name)


def load_chat_embeddings(file_path):
    """
    Loads a locally saved FAISS index.

    Args:
        file_path (str): Path to the FAISS index file.

    Returns:
        FAISS: The loaded FAISS vector store.
    """
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = OpenAIEmbeddings()
    db = FAISS.load_local(
        folder_path="embeddings", index_name=name, embeddings=embeddings
    )
    return db


def results_from_db(db: FAISS, question: str, num_results: int = 10) -> list:
    """
    Performs a similarity search on the FAISS vector store.

    Args:
        db (FAISS): The FAISS vector store.
        question (str): The query string.
        num_results (int, optional): Number of top results to retrieve. Defaults to 10.

    Returns:
        list: List of matching Document objects.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question: str, results: list, num_results: int = 5) -> list:
    """
    Reranks the search results based on fuzzy string matching.

    Args:
        question (str): The original query string.
        results (list): List of Document objects from the initial search.
        num_results (int, optional): Number of top results to return after reranking. Defaults to 5.

    Returns:
        list: Reranked list of Document objects.
    """
    filtered_question = filter_stopwords(question)
    if filtered_question == "":
        return results[-num_results:]
    
    scores_and_results = []
    for result in results:
        score = fuzz.partial_ratio(filtered_question, result.page_content)
        scores_and_results.append((score, result))

    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    reranked = [result for score, result in scores_and_results]

    return reranked[:num_results]


def filter_stopwords(question: str) -> str:
    """
    Removes stopwords from the query string.

    Args:
        question (str): The original query string.

    Returns:
        str: The filtered query string without stopwords.
    """
    stop_words = set(stopwords.words("english"))
    words = word_tokenize(question)
    filtered_words = [word for word in words if word.lower() not in stop_words]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(question: str, db: FAISS, llm_name: Union[str, ChatOpenAI], hypothetical: bool):
    """
    Performs a QA operation by querying the FAISS vector store and generating an answer using the LLM.

    Args:
        question (str): The user's question.
        db (FAISS): The FAISS vector store.
        llm_name (str or ChatOpenAI): The name of the LLM model or an instance of ChatOpenAI.
        hypothetical (bool): Flag to determine if using a hypothetical embedding.

    Returns:
        tuple: Generated answer and formatted sources.
    """
    llm = create_llm(llm_name)
    if hypothetical:
        hypothetical_answer = hypothetical_document_embeddings(question, llm)
        results = results_from_db(db, hypothetical_answer)
    else:
        results = results_from_db(db, question)
    
    reranked_results = rerank_fuzzy_matching(question, results)
    reranked_content = [result.page_content for result in reranked_results]

    if isinstance(llm_name, ChatOpenAI):
        message = f"{chat_prompt} ---------- Context: {reranked_content} -------- User Question: {question} ---------- Response:"
    else:
        message = f"Answer the user question based on the context. Question: {question} Context: {reranked_content[:2]} Answer:"
    
    formatted_sources = source_formatter(reranked_results)
    output_message = llm.invoke(message) if isinstance(llm, ChatOpenAI) else llm(message)
    output = output_message.content if isinstance(output_message, BaseMessage) else output_message
    return output, formatted_sources


def source_formatter(sources: list) -> str:
    """
    Formats the sources for display or logging.

    Args:
        sources (list): List of Document objects.

    Returns:
        str: Formatted string containing source information.
    """
    formatted_strings = []
    for doc in sources:
        source_name = os.path.basename(doc.metadata.get("source", "unknown_source"))
        source_content = doc.page_content.replace("\n", " ")
        formatted_string = f"Source name: {source_name} | Source content: '{source_content}' - end of content"
        formatted_strings.append(formatted_string)
    final_string = "\n\n\n".join(formatted_strings)
    return final_string


def create_llm(llm_name: Union[str, ChatOpenAI]) -> ChatOpenAI:
    """
    Creates an instance of the ChatOpenAI LLM.

    Args:
        llm_name (str or ChatOpenAI): The name of the LLM model or an existing ChatOpenAI instance.

    Returns:
        ChatOpenAI: An instance of the ChatOpenAI LLM.
    """
    if isinstance(llm_name, ChatOpenAI):
        return llm_name
    elif isinstance(llm_name, str):
        llm = ChatOpenAI(model_name=llm_name)
        return llm
    else:
        raise ValueError("llm_name must be a string or an instance of ChatOpenAI")


def hypothetical_document_embeddings(question: str, llm: ChatOpenAI) -> str:
    """
    Generates hypothetical embeddings for a given question using the LLM.

    Args:
        question (str): The original question.
        llm (ChatOpenAI): The ChatOpenAI LLM instance.

    Returns:
        str: The hypothetical embedding generated by the LLM.
    """
    message = f"{hypothetical_prompt} {question} :"
    output_message = llm.invoke(message)
    output = output_message.content if isinstance(output_message, BaseMessage) else output_message
    print("output: ", output)
    return output
