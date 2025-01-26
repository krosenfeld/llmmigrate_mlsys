
import os

from langchain_community.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.llms import OpenAI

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
    Create embeddings for all documents in a directory and save them locally.

    Args:
        directory_path (str): Path to the directory containing documents.
        name (str): Name for the saved FAISS index.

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
    Load a locally saved FAISS vector store for a chat document.

    Args:
        file_path (str): Path to the chat document.

    Returns:
        FAISS: The loaded FAISS vector store.
    """
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = OpenAIEmbeddings()
    db = FAISS.load_local(
        folder_path="embeddings", index_name=name, embeddings=embeddings
    )
    return db


def results_from_db(db: FAISS, question: str, num_results: int = 10) -> List[Document]:
    """
    Perform a similarity search on the FAISS vector store.

    Args:
        db (FAISS): The FAISS vector store.
        question (str): The query question.
        num_results (int, optional): Number of top results to retrieve. Defaults to 10.

    Returns:
        List[Document]: The list of most similar documents.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(
    question: str, results: List[Document], num_results: int = 5
) -> List[Document]:
    """
    Rerank search results based on fuzzy string matching.

    Args:
        question (str): The original query question.
        results (List[Document]): The list of search results.
        num_results (int, optional): Number of top reranked results to return. Defaults to 5.

    Returns:
        List[Document]: The reranked list of documents.
    """
    filtered_question = filter_stopwords(question)
    if not filtered_question:
        return results[-5:]
    
    scores_and_results = [
        (fuzz.partial_ratio(question, result.page_content), result) for result in results
    ]

    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    reranked = [result for score, result in scores_and_results]

    return reranked[:num_results]


def filter_stopwords(question: str) -> str:
    """
    Remove stopwords from the input question.

    Args:
        question (str): The query question.

    Returns:
        str: The question without stopwords.
    """
    words = word_tokenize(question)
    filtered_words = [
        word for word in words if word.lower() not in stopwords.words("english")
    ]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(
    question: str,
    db: FAISS,
    llm_name: Union[str, OpenAI],
    hypothetical: bool,
) -> Tuple[str, str]:
    """
    Generate an answer to the user's question based on the FAISS vector store.

    Args:
        question (str): The user's question.
        db (FAISS): The FAISS vector store containing document embeddings.
        llm_name (Union[str, OpenAI]): The LLM model name or an OpenAI instance.
        hypothetical (bool): Whether to use a hypothetical LLM for embedding the question.

    Returns:
        Tuple[str, str]: The generated answer and formatted sources.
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
        message = (
            f"{chat_prompt} ---------- Context: {reranked_content} -------- "
            f"User Question: {question} ---------- Response:"
        )
    else:
        message = (
            f"Answer the user question based on the context. Question: {question} "
            f"Context: {reranked_content[:2]} Answer:"
        )
    
    formatted_sources = source_formatter(reranked_results)
    output = llm(message)
    
    return output, formatted_sources


def source_formatter(sources: List[Document]) -> str:
    """
    Format the sources of the answer for display.

    Args:
        sources (List[Document]): The list of source documents.

    Returns:
        str: A formatted string of sources.
    """
    formatted_strings = []
    for doc in sources:
        source_path = doc.metadata.get("source", "Unknown Source")
        source_name = os.path.basename(source_path)
        source_content = doc.page_content.replace("\n", " ")
        formatted_string = (
            f"Source name: {source_name} | Source content: '{source_content}' - end of content"
        )
        formatted_strings.append(formatted_string)
    
    final_string = "\n\n\n".join(formatted_strings)
    return final_string


def create_llm(llm_name: Union[str, OpenAI]) -> OpenAI:
    """
    Create an OpenAI LLM instance or return the provided instance.

    Args:
        llm_name (Union[str, OpenAI]): The model name or an OpenAI instance.

    Returns:
        OpenAI: The created or provided OpenAI instance.
    """
    if isinstance(llm_name, str):
        llm = OpenAI(model_name=llm_name)
    else:
        llm = llm_name
    return llm


def hypothetical_document_embeddings(question: str, llm: OpenAI) -> str:
    """
    Generate a hypothetical embedding for the given question using the LLM.

    Args:
        question (str): The user's question.
        llm (OpenAI): The OpenAI LLM instance.

    Returns:
        str: The hypothetical embedding generated by the LLM.
    """
    message = f"{hypothetical_prompt} {question} :"
    output = llm(message)
    print("output:", output)
    return output
