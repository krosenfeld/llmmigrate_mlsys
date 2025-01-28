
import os

from langchain_community.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_openai.vectorstores import FAISS
from langchain_openai.llms import ChatOpenAI

from fuzzywuzzy import fuzz

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from my_prompts import chat_prompt, hypothetical_prompt

from summary_utils import doc_loader, remove_special_tokens, directory_loader

nltk.download("stopwords")
nltk.download("punkt")


def create_and_save_directory_embeddings(directory_path: str, name: str) -> FAISS:
    """
    Create embeddings for all documents in a directory and save them locally.

    Args:
        directory_path (str): Path to the directory containing documents.
        name (str): Name for the saved embedding index.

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


def create_and_save_chat_embeddings(file_path: str) -> None:
    """
    Create embeddings for a single chat document and save them locally.

    Args:
        file_path (str): Path to the chat document.
    """
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = OpenAIEmbeddings()
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="embeddings", index_name=name)


def load_chat_embeddings(file_path: str) -> FAISS:
    """
    Load previously saved chat embeddings from local storage.

    Args:
        file_path (str): Path to the chat embedding file.

    Returns:
        FAISS: The loaded FAISS vector store containing the embeddings.
    """
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = OpenAIEmbeddings()
    db = FAISS.load_local(
        folder_path="embeddings", index_name=name, embeddings=embeddings
    )
    return db


def results_from_db(db: FAISS, question: str, num_results: int = 10) -> List:
    """
    Perform a similarity search on the FAISS vector store.

    Args:
        db (FAISS): The FAISS vector store to search.
        question (str): The query string.
        num_results (int, optional): Number of top results to retrieve. Defaults to 10.

    Returns:
        List: A list of documents most similar to the query.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question: str, results: List, num_results: int = 5) -> List:
    """
    Rerank the search results based on fuzzy string matching.

    Args:
        question (str): The original query string.
        results (List): List of search result documents.
        num_results (int, optional): Number of top reranked results to return. Defaults to 5.

    Returns:
        List: A reranked list of documents based on fuzzy matching scores.
    """
    filtered_question = filter_stopwords(question)
    if not filtered_question:
        return results[-num_results:]

    scores_and_results = []
    for result in results:
        score = fuzz.partial_ratio(filtered_question, result.page_content)
        scores_and_results.append((score, result))

    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    reranked = [result for score, result in scores_and_results[:num_results]]

    return reranked


def filter_stopwords(question: str) -> str:
    """
    Remove stopwords from the question to improve fuzzy matching.

    Args:
        question (str): The query string.

    Returns:
        str: The filtered query string without stopwords.
    """
    words = word_tokenize(question)
    filtered_words = [word for word in words if word.lower() not in stopwords.words("english")]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(
    question: str,
    db: FAISS,
    llm_name: Union[str, ChatOpenAI],
    hypothetical: bool = False,
) -> Tuple[str, str]:
    """
    Answer a question using the FAISS vector store and a language model.

    Args:
        question (str): The question to answer.
        db (FAISS): The FAISS vector store containing document embeddings.
        llm_name (Union[str, ChatOpenAI]): The name of the language model or an instance of ChatOpenAI.
        hypothetical (bool, optional): Whether to use a hypothetical prompt. Defaults to False.

    Returns:
        Tuple[str, str]: The generated answer and the formatted sources.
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

    if isinstance(llm_name, ChatOpenAI):
        message = f"Answer the user question based on the context. Question: {question} Context: {reranked_content[:2]} Answer:"
    else:
        message = f"{chat_prompt} ---------- Context: {reranked_content} -------- User Question: {question} ---------- Response:"

    formatted_sources = source_formatter(reranked_results)
    output = llm(message)
    return output, formatted_sources


def source_formatter(sources: List) -> str:
    """
    Format the sources for display or logging.

    Args:
        sources (List): List of source documents.

    Returns:
        str: Formatted string containing source information.
    """
    formatted_strings = []
    for doc in sources:
        source_name = os.path.basename(doc.metadata.get("source", "Unknown Source"))
        source_content = doc.page_content.replace("\n", " ")
        formatted_string = f"Source name: {source_name} | Source content: '{source_content}' - end of content"
        formatted_strings.append(formatted_string)
    final_string = "\n\n\n".join(formatted_strings)
    return final_string


def create_llm(llm_name: Union[str, ChatOpenAI]) -> ChatOpenAI:
    """
    Create a language model instance.

    Args:
        llm_name (Union[str, ChatOpenAI]): The name of the language model or an existing ChatOpenAI instance.

    Returns:
        ChatOpenAI: An instance of the ChatOpenAI language model.
    """
    if isinstance(llm_name, ChatOpenAI):
        return llm_name
    else:
        llm = ChatOpenAI(model_name=llm_name)
    return llm


def hypothetical_document_embeddings(question: str, llm: ChatOpenAI) -> str:
    """
    Generate a hypothetical answer using the language model for improved embeddings.

    Args:
        question (str): The original question.
        llm (ChatOpenAI): The language model instance.

    Returns:
        str: The hypothetical answer generated by the language model.
    """
    message = f"{hypothetical_prompt} {question} :"
    output = llm(message)
    print("output: ", output)
    return output
