
import os

from langchain_community.text_splitters import RecursiveCharacterTextSplitter
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI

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
    Create embeddings for all documents in a directory and save the FAISS vector store locally.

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


def create_and_save_chat_embeddings(file_path: str) -> None:
    """
    Create embeddings for a single document and save the FAISS vector store locally.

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


def load_chat_embeddings(file_path: str) -> FAISS:
    """
    Load a locally saved FAISS vector store.

    Args:
        file_path (str): Path to the document file whose embeddings are to be loaded.

    Returns:
        FAISS: The loaded FAISS vector store instance.
    """
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = OpenAIEmbeddings()
    db = FAISS.load_local(
        folder_path="embeddings", index_name=name, embeddings=embeddings
    )
    return db


def results_from_db(db: FAISS, question: str, num_results: int = 10) -> List[Any]:
    """
    Perform a similarity search on the FAISS vector store.

    Args:
        db (FAISS): The FAISS vector store instance.
        question (str): The query string.
        num_results (int, optional): Number of top results to retrieve. Defaults to 10.

    Returns:
        List[Any]: List of documents most similar to the query.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question: str, results: List[Any], num_results: int = 5) -> List[Any]:
    """
    Rerank search results based on fuzzy string matching.

    Args:
        question (str): The original query string.
        results (List[Any]): Initial list of search results.
        num_results (int, optional): Number of top reranked results to return. Defaults to 5.

    Returns:
        List[Any]: Reranked list of documents.
    """
    filtered_question = filter_stopwords(question)
    if not filtered_question:
        # If the question consists only of stopwords, return the last few results
        return results[-num_results:]
    
    scores_and_results = []
    for result in results:
        score = fuzz.partial_ratio(filtered_question, result.page_content)
        scores_and_results.append((score, result))

    # Sort by score in descending order
    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    reranked = [result for score, result in scores_and_results]

    return reranked[:num_results]


def filter_stopwords(text: str) -> str:
    """
    Remove stopwords from the input text.

    Args:
        text (str): The input string from which to remove stopwords.

    Returns:
        str: The filtered string without stopwords.
    """
    stop_words = set(stopwords.words("english"))
    words = word_tokenize(text)
    filtered_words = [word for word in words if word.lower() not in stop_words]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(question: str, db: FAISS, llm_name: Union[str, ChatOpenAI], hypothetical: bool) -> Tuple[str, str]:
    """
    Answer a question based on documents in the FAISS vector store.

    Args:
        question (str): The user's question.
        db (FAISS): The FAISS vector store instance.
        llm_name (Union[str, ChatOpenAI]): Name of the LLM model or an instance of ChatOpenAI.
        hypothetical (bool): Whether to use a hypothetical embedding approach.

    Returns:
        Tuple[str, str]: The model's answer and the formatted sources.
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
    output_message = llm(message)
    output = output_message.content  # Extract the content from the ChatOpenAI response
    return output, formatted_sources


def source_formatter(sources: List[Any]) -> str:
    """
    Format the sources for display or logging.

    Args:
        sources (List[Any]): List of documents to format.

    Returns:
        str: Formatted string of sources.
    """
    formatted_strings = []
    for doc in sources:
        source_path = doc.metadata.get("source", "Unknown Source")
        source_name = os.path.basename(source_path)
        source_content = doc.page_content.replace("\n", " ")
        formatted_string = f"Source name: {source_name} | Source content: '{source_content}' - end of content"
        formatted_strings.append(formatted_string)
    
    final_string = "\n\n\n".join(formatted_strings)
    return final_string


def create_llm(llm_name: Union[str, ChatOpenAI]) -> ChatOpenAI:
    """
    Create an instance of the LLM.

    Args:
        llm_name (Union[str, ChatOpenAI]): Name of the LLM model or an instance of ChatOpenAI.

    Returns:
        ChatOpenAI: An instance of ChatOpenAI.
    """
    if isinstance(llm_name, ChatOpenAI):
        return llm_name
    elif isinstance(llm_name, str):
        llm = ChatOpenAI(model_name=llm_name)
        return llm
    else:
        raise ValueError("llm_name must be a string or an instance of ChatOpenAI.")


def hypothetical_document_embeddings(question: str, llm: ChatOpenAI) -> str:
    """
    Generate a hypothetical embedding for the question using the LLM.

    Args:
        question (str): The user's question.
        llm (ChatOpenAI): An instance of ChatOpenAI.

    Returns:
        str: The hypothetical embedding generated by the LLM.
    """
    message = f"{hypothetical_prompt} {question} :"
    output_message = llm(message)
    output = output_message.content  # Extract the content from the ChatOpenAI response
    print("Hypothetical Output:", output)
    return output
