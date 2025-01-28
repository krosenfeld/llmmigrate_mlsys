
import os

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.llms import OpenAI

from fuzzywuzzy import fuzz

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from my_prompts import chat_prompt, hypothetical_prompt

from summary_utils import doc_loader, remove_special_tokens, directory_loader

# Ensure necessary NLTK data packages are downloaded
nltk.download("stopwords")
nltk.download("punkt")


def create_and_save_directory_embeddings(directory_path: str, name: str) -> FAISS:
    """
    Create embeddings for all documents in a directory and save the FAISS index locally.

    Args:
        directory_path (str): Path to the directory containing documents.
        name (str): Name to assign to the FAISS index.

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
    Load a locally saved FAISS index for a specific chat document.

    Args:
        file_path (str): Path to the chat document file.

    Returns:
        FAISS: The loaded FAISS vector store instance.
    """
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = OpenAIEmbeddings()
    db = FAISS.load_local(folder_path="embeddings", index_name=name, embeddings=embeddings)
    return db


def results_from_db(db: FAISS, question: str, num_results: int = 10) -> List[Document]:
    """
    Perform a similarity search in the FAISS vector store.

    Args:
        db (FAISS): The FAISS vector store instance.
        question (str): The query string.
        num_results (int, optional): Number of top results to retrieve. Defaults to 10.

    Returns:
        List[Document]: List of documents most similar to the query.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question: str, results: List[Document], num_results: int = 5) -> List[Document]:
    """
    Rerank the search results based on fuzzy string matching.

    Args:
        question (str): The original query string.
        results (List[Document]): List of documents retrieved from the vector store.
        num_results (int, optional): Number of top results to return after reranking. Defaults to 5.

    Returns:
        List[Document]: Reranked list of top documents.
    """
    filtered_question = filter_stopwords(question)
    if filtered_question == "":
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
    Remove English stopwords from the query string.

    Args:
        question (str): The original query string.

    Returns:
        str: The query string with stopwords removed.
    """
    words = word_tokenize(question)
    filtered_words = [word for word in words if word.lower() not in stopwords.words("english")]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(question: str, db: FAISS, llm_name: Union[str, OpenAI], hypothetical: bool) -> Tuple[str, str]:
    """
    Generate an answer to the user's question based on the embedded documents in the FAISS vector store.

    Args:
        question (str): The user's question.
        db (FAISS): The FAISS vector store instance.
        llm_name (Union[str, OpenAI]): The language model to use for generating the answer.
        hypothetical (bool): Whether to use a hypothetical embedding approach.

    Returns:
        Tuple[str, str]: The generated answer and the formatted sources used.
    """
    llm = create_llm(llm_name)
    
    if hypothetical:
        hypothetical_answer = hypothetical_document_embeddings(question, llm)
        results = results_from_db(db, hypothetical_answer)
    else:
        results = results_from_db(db, question)
    
    reranked_results = rerank_fuzzy_matching(question, results)
    reranked_content = [result.page_content for result in reranked_results]

    if isinstance(llm_name, OpenAI):
        message = f"{chat_prompt} ---------- Context: {reranked_content} -------- User Question: {question} ---------- Response:"
    else:
        message = f"Answer the user question based on the context. Question: {question} Context: {reranked_content[:2]} Answer:"
    
    formatted_sources = source_formatter(reranked_results)
    output = llm(message)
    return output, formatted_sources


def source_formatter(sources: List[Document]) -> str:
    """
    Format the sources for display or logging.

    Args:
        sources (List[Document]): List of documents to format.

    Returns:
        str: The formatted string representing the sources.
    """
    formatted_strings = []
    for doc in sources:
        source_path = doc.metadata.get("source", "Unknown Source")
        source_name = os.path.basename(source_path)
        source_content = doc.page_content.replace("\n", " ")  # Replace newlines with spaces
        formatted_string = f"Source name: {source_name} | Source content: '{source_content}' - end of content"
        formatted_strings.append(formatted_string)
    
    final_string = "\n\n\n".join(formatted_strings)
    return final_string


def create_llm(llm_name: Union[str, OpenAI]) -> OpenAI:
    """
    Instantiate the language model.

    Args:
        llm_name (Union[str, OpenAI]): The name of the model or an existing OpenAI instance.

    Returns:
        OpenAI: The instantiated language model.
    """
    if isinstance(llm_name, OpenAI):
        return llm_name
    else:
        llm = OpenAI(model_name=llm_name)
    return llm


def hypothetical_document_embeddings(question: str, llm: OpenAI) -> str:
    """
    Generate a hypothetical embedding for the question using the language model.

    Args:
        question (str): The user's question.
        llm (OpenAI): The language model instance.

    Returns:
        str: The hypothetical embedding or transformed question.
    """
    message = f"{hypothetical_prompt} {question} :"
    output = llm(message)
    print("Output:", output)
    return output
