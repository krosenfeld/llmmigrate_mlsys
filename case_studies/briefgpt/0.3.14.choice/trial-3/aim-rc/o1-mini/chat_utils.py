
import os

from langchain_text_splitters.recursive_character import RecursiveCharacterTextSplitter
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores.faiss import FAISS
from langchain_openai import ChatOpenAI  # Using ChatOpenAI instead of OpenAI for enhanced capabilities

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
    Create embeddings for all documents in a directory and save the FAISS index locally.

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


def create_and_save_chat_embeddings(file_path: str) -> None:
    """
    Create embeddings for a single chat document and save the FAISS index locally.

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


def load_chat_embeddings(file_path: str) -> FAISS:
    """
    Load a FAISS index for a specific chat document.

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


def results_from_db(db: FAISS, question: str, num_results: int = 10) -> List[FAISS.Document]:
    """
    Retrieve the most similar documents from the FAISS vector store based on the query.

    Args:
        db (FAISS): The FAISS vector store.
        question (str): The query string.
        num_results (int, optional): Number of top results to retrieve. Defaults to 10.

    Returns:
        List[FAISS.Document]: A list of the most similar documents.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question: str, results: List[FAISS.Document], num_results: int = 5) -> List[FAISS.Document]:
    """
    Rerank the retrieved documents using fuzzy string matching.

    Args:
        question (str): The original query string.
        results (List[FAISS.Document]): The list of retrieved documents.
        num_results (int, optional): Number of top reranked results to return. Defaults to 5.

    Returns:
        List[FAISS.Document]: A reranked list of documents based on fuzzy matching scores.
    """
    filtered_question = filter_stopwords(question)
    if filtered_question.strip() == "":
        return results[-num_results:]
    
    scores_and_results = []
    for result in results:
        score = fuzz.partial_ratio(filtered_question, result.page_content)
        scores_and_results.append((score, result))

    # Sort by score in descending order
    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    reranked = [result for score, result in scores_and_results]

    return reranked[:num_results]


def filter_stopwords(question: str) -> str:
    """
    Remove stopwords from the query string.

    Args:
        question (str): The original query string.

    Returns:
        str: The query string after stopword removal.
    """
    words = word_tokenize(question)
    stop_words = set(stopwords.words("english"))
    filtered_words = [word for word in words if word.lower() not in stop_words]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(question: str, db: FAISS, llm_name: Union[str, ChatOpenAI], hypothetical: bool) -> Tuple[str, str]:
    """
    Generate an answer to the user's question based on the most relevant documents.

    Args:
        question (str): The user's question.
        db (FAISS): The FAISS vector store containing document embeddings.
        llm_name (Union[str, ChatOpenAI]): The language model name or instance to use.
        hypothetical (bool): Whether to use a hypothetical prompt for generating embeddings.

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


def source_formatter(sources: List[FAISS.Document]) -> str:
    """
    Format the source documents for display or logging.

    Args:
        sources (List[FAISS.Document]): The list of source documents.

    Returns:
        str: A formatted string containing source names and brief content.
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
    Initialize the language model.

    Args:
        llm_name (Union[str, ChatOpenAI]): The name of the language model or an instance of ChatOpenAI.

    Returns:
        ChatOpenAI: The initialized language model.
    """
    if isinstance(llm_name, ChatOpenAI):
        return llm_name
    else:
        llm = ChatOpenAI(model_name=llm_name)
    return llm


def hypothetical_document_embeddings(question: str, llm: ChatOpenAI) -> str:
    """
    Generate a hypothetical embedding for the question using a separate language model instance.

    Args:
        question (str): The user's question.
        llm (ChatOpenAI): The language model instance to use for generating embeddings.

    Returns:
        str: The hypothetical embedding generated by the language model.
    """
    message = f"{hypothetical_prompt} {question} :"
    output = llm(message)
    print("output: ", output)
    return output
