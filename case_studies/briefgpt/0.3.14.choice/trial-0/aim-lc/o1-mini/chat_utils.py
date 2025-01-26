
import os

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings.openai import OpenAIEmbeddings
from langchain_community.vectorstores.faiss import FAISS
from langchain_community.chat_models.openai import ChatOpenAI

from fuzzywuzzy import fuzz

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from my_prompts import chat_prompt, hypothetical_prompt

from summary_utils import doc_loader, remove_special_tokens, directory_loader

from langchain_core.messages import HumanMessage

nltk.download("stopwords")
nltk.download("punkt")


def create_and_save_directory_embeddings(directory_path, name):
    """
    Creates embeddings for all documents in a directory and saves them using FAISS.

    Args:
        directory_path (str): Path to the directory containing documents.
        name (str): Name for the FAISS index.

    Returns:
        FAISS: The FAISS vector store instance.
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
    Creates embeddings for a single document and saves them using FAISS.

    Args:
        file_path (str): Path to the document file.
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
    Loads a FAISS vector store from a local directory.

    Args:
        file_path (str): Path to the document file.

    Returns:
        FAISS: The loaded FAISS vector store instance.
    """
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = OpenAIEmbeddings()
    db = FAISS.load_local(
        folder_path="embeddings", index_name=name, embeddings=embeddings
    )
    return db


def results_from_db(db: FAISS, question, num_results=10):
    """
    Performs a similarity search in the FAISS vector store.

    Args:
        db (FAISS): The FAISS vector store instance.
        question (str): The query string.
        num_results (int, optional): Number of top results to retrieve. Defaults to 10.

    Returns:
        List[Document]: List of similar documents.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question, results, num_results=5):
    """
    Reranks the search results based on fuzzy matching scores.

    Args:
        question (str): The original query string.
        results (List[Document]): List of documents from the similarity search.
        num_results (int, optional): Number of top reranked results to return. Defaults to 5.

    Returns:
        List[Document]: Reranked list of documents.
    """
    filtered_question = filter_stopwords(question)
    if filtered_question == "":
        return results[-5:]
    
    scores_and_results = []
    for result in results:
        score = fuzz.partial_ratio(filtered_question, result.page_content)
        scores_and_results.append((score, result))
    
    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    reranked = [result for score, result in scores_and_results]
    
    return reranked[:num_results]


def filter_stopwords(question):
    """
    Removes stopwords from the query string.

    Args:
        question (str): The original query string.

    Returns:
        str: Query string with stopwords removed.
    """
    words = word_tokenize(question)
    stop_words = set(stopwords.words("english"))
    filtered_words = [word for word in words if word.lower() not in stop_words]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(question, db, llm_name, hypothetical):
    """
    Retrieves answers from the FAISS vector store and generates a response using the LLM.

    Args:
        question (str): The user's question.
        db (FAISS): The FAISS vector store instance.
        llm_name (str or ChatOpenAI): The language model to use.
        hypothetical (bool): Whether to use hypothetical document embeddings.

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

    if isinstance(llm_name, str):
        message_content = (
            f"{chat_prompt} ---------- Context: {reranked_content} -------- "
            f"User Question: {question} ---------- Response:"
        )
        message = HumanMessage(content=message_content)
    else:
        # Assuming llm_name is already a ChatOpenAI instance
        message = HumanMessage(content=question)
    
    formatted_sources = source_formatter(reranked_results)
    output_message = llm.invoke([message])
    
    return output_message.content, formatted_sources


def source_formatter(sources):
    """
    Formats the sources for display.

    Args:
        sources (List[Document]): List of source documents.

    Returns:
        str: Formatted sources string.
    """
    formatted_strings = []
    for doc in sources:
        source_name = doc.metadata.get("source", "").split("\\")[-1]
        source_content = doc.page_content.replace("\n", " ")  # Replace newlines with spaces
        formatted_string = (
            f"Source name: {source_name} | Source content: '{source_content}' - end of content"
        )
        formatted_strings.append(formatted_string)
    
    final_string = "\n\n\n".join(formatted_strings)
    return final_string


def create_llm(llm_name):
    """
    Creates a language model instance.

    Args:
        llm_name (str or ChatOpenAI): The model name or an existing ChatOpenAI instance.

    Returns:
        ChatOpenAI: The language model instance.
    """
    if isinstance(llm_name, str):
        llm = ChatOpenAI(model_name=llm_name)
        return llm
    elif isinstance(llm_name, ChatOpenAI):
        return llm_name
    else:
        raise ValueError("llm_name must be a string or ChatOpenAI instance.")


def hypothetical_document_embeddings(question, llm):
    """
    Generates a hypothetical answer embedding using the LLM.

    Args:
        question (str): The original query string.
        llm (ChatOpenAI): The language model instance.

    Returns:
        str: Hypothetical answer generated by the LLM.
    """
    message_content = f"{hypothetical_prompt} {question} :"
    message = HumanMessage(content=message_content)
    output_message = llm.invoke([message])
    print("Hypothetical output: ", output_message.content)
    return output_message.content
