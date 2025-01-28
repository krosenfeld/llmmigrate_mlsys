
import os

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS

from fuzzywuzzy import fuzz

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from my_prompts import chat_prompt, hypothetical_prompt

from summary_utils import doc_loader, remove_special_tokens, directory_loader

# Download necessary NLTK data
nltk.download("stopwords")
nltk.download("punkt")


def create_and_save_directory_embeddings(directory_path, name):
    """
    Creates embeddings for all documents in a directory and saves the FAISS index locally.

    Args:
        directory_path (str): Path to the directory containing documents.
        name (str): Name to assign to the saved index.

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
    Loads a locally saved FAISS index for chat embeddings.

    Args:
        file_path (str): Path to the chat document file.

    Returns:
        FAISS: The loaded FAISS vector store.
    """
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = OpenAIEmbeddings()
    db = FAISS.load_local(
        folder_path="embeddings", index_name=name, embeddings=embeddings
    )
    return db


def results_from_db(db: FAISS, question, num_results=10):
    """
    Retrieves similar documents from the FAISS vector store based on the question.

    Args:
        db (FAISS): The FAISS vector store.
        question (str): The query question.
        num_results (int, optional): Number of top results to retrieve. Defaults to 10.

    Returns:
        List[Document]: A list of similar documents.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question, results, num_results=5):
    """
    Reranks the search results based on fuzzy string matching.

    Args:
        question (str): The original query question.
        results (List[Document]): The initial search results.
        num_results (int, optional): Number of top reranked results to return. Defaults to 5.

    Returns:
        List[Document]: Reranked list of documents.
    """
    filtered_question = filter_stopwords(question)
    if filtered_question == "":
        return results[-5:]
    
    scores_and_results = []
    for result in results:
        score = fuzz.partial_ratio(question, result.page_content)
        scores_and_results.append((score, result))

    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    reranked = [result for score, result in scores_and_results]
    return reranked[:num_results]


def filter_stopwords(question):
    """
    Removes stopwords from the input question.

    Args:
        question (str): The query question.

    Returns:
        str: The question with stopwords removed.
    """
    words = word_tokenize(question)
    # Convert words to lowercase to ensure stopwords match
    filtered_words = [word for word in words if word.lower() not in stopwords.words("english")]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(question, db, llm_name, hypothetical):
    """
    Answers a question based on documents in the FAISS vector store.

    Args:
        question (str): The user's question.
        db (FAISS): The FAISS vector store containing document embeddings.
        llm_name (str or ChatOpenAI): The language model to use for generating the answer.
        hypothetical (bool): Whether to use a hypothetical prompt.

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

    if not isinstance(llm_name, str):
        message = (
            f"Answer the user question based on the context. "
            f"Question: {question} "
            f"Context: {reranked_content[:2]} "
            f"Answer:"
        )
    else:
        message = (
            f"{chat_prompt} ---------- Context: {reranked_content} -------- "
            f"User Question: {question} ---------- Response:"
        )
    
    formatted_sources = source_formatter(reranked_results)
    output = llm(message)
    return output, formatted_sources


def source_formatter(sources):
    """
    Formats the sources from the search results for display.

    Args:
        sources (List[Document]): The list of documents to format.

    Returns:
        str: Formatted string containing source names and contents.
    """
    formatted_strings = []
    for doc in sources:
        source_name = doc.metadata["source"].split("\\")[-1]
        source_content = doc.page_content.replace("\n", " ")  # Replace newlines with spaces
        formatted_string = (
            f"Source name: {source_name} | Source content: '{source_content}' - end of content"
        )
        formatted_strings.append(formatted_string)
    final_string = "\n\n\n".join(formatted_strings)
    return final_string


def create_llm(llm_name):
    """
    Creates an instance of the language model.

    Args:
        llm_name (str or ChatOpenAI): The name of the LLM or an existing LLM instance.

    Returns:
        ChatOpenAI or Any: The language model instance.
    """
    if not isinstance(llm_name, str):
        return llm_name
    else:
        llm = ChatOpenAI(model=llm_name)
    return llm


def hypothetical_document_embeddings(question, llm):
    """
    Generates a hypothetical answer using the language model.

    Args:
        question (str): The user's question.
        llm (ChatOpenAI): The language model instance.

    Returns:
        str: The hypothetical answer generated by the LLM.
    """
    message = f"{hypothetical_prompt} {question} :"
    output = llm(message)
    print("output: ", output)
    return output
