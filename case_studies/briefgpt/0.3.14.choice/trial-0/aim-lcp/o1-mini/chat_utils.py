
import os

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.vectorstores import FAISS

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
        name (str): Name for the saved FAISS index.

    Returns:
        FAISS: The FAISS vector store instance.
    """
    embeddings = OpenAIEmbeddings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    
    # Load documents from the directory
    docs = directory_loader(directory_path)
    
    # Split documents into chunks
    split_docs = splitter.split_documents(docs)
    
    # Remove special tokens from the split documents
    processed_split_docs = remove_special_tokens(split_docs)
    
    # Create FAISS vector store from the processed documents
    db = FAISS.from_documents(processed_split_docs, embeddings)
    
    # Save the FAISS index locally
    db.save_local(folder_path="directory_embeddings", index_name=name)
    
    return db


def create_and_save_chat_embeddings(file_path: str) -> None:
    """
    Create embeddings for a single chat document and save the FAISS index locally.

    Args:
        file_path (str): Path to the chat document file.
    """
    # Extract the base name without extension for indexing
    name = os.path.splitext(os.path.basename(file_path))[0]
    
    embeddings = OpenAIEmbeddings()
    
    # Load the document
    doc = doc_loader(file_path)
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    
    # Split the document into chunks
    split_docs = splitter.split_documents(doc)
    
    # Remove special tokens from the split documents
    processed_split_docs = remove_special_tokens(split_docs)
    
    # Create FAISS vector store from the processed documents
    db = FAISS.from_documents(processed_split_docs, embeddings)
    
    # Save the FAISS index locally
    db.save_local(folder_path="embeddings", index_name=name)


def load_chat_embeddings(file_path: str) -> FAISS:
    """
    Load a locally saved FAISS index for chat embeddings.

    Args:
        file_path (str): Path to the chat document file.

    Returns:
        FAISS: The loaded FAISS vector store instance.
    """
    # Extract the base name without extension for indexing
    name = os.path.splitext(os.path.basename(file_path))[0]
    
    embeddings = OpenAIEmbeddings()
    
    # Load the FAISS index from the local storage
    db = FAISS.load_local(
        folder_path="embeddings",
        index_name=name,
        embeddings=embeddings
    )
    
    return db


def results_from_db(db: FAISS, question: str, num_results: int = 10) -> List:
    """
    Perform a similarity search in the FAISS vector store.

    Args:
        db (FAISS): The FAISS vector store instance.
        question (str): The query string.
        num_results (int, optional): Number of top results to retrieve. Defaults to 10.

    Returns:
        List: List of documents most similar to the query.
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
        List: Reranked list of documents.
    """
    filtered_question = filter_stopwords(question)
    if filtered_question == "":
        return results[-num_results:]
    
    scores_and_results = []
    for result in results:
        score = fuzz.partial_ratio(filtered_question, result.page_content)
        scores_and_results.append((score, result))

    # Sort based on the fuzzy matching score in descending order
    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    
    # Extract the top reranked results
    reranked = [result for score, result in scores_and_results]
    
    return reranked[:num_results]


def filter_stopwords(text: str) -> str:
    """
    Remove English stopwords from the given text.

    Args:
        text (str): Input text.

    Returns:
        str: Text after removing stopwords.
    """
    words = word_tokenize(text)
    filtered_words = [word for word in words if word.lower() not in stopwords.words("english")]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(question: str, db: FAISS, llm_name: Union[str, ChatOpenAI], hypothetical: bool) -> Tuple[str, str]:
    """
    Answer a question based on embeddings in the FAISS vector store.

    Args:
        question (str): The user's question.
        db (FAISS): The FAISS vector store instance.
        llm_name (Union[str, ChatOpenAI]): The name of the LLM model or an instance of ChatOpenAI.
        hypothetical (bool): Whether to use hypothetical embeddings.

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

    # Construct the prompt based on whether a custom LLM instance is provided
    if not isinstance(llm_name, str):
        message = f"Answer the user question based on the context. Question: {question} Context: {reranked_content[:2]} Answer:"
    else:
        message = f"{chat_prompt} ---------- Context: {reranked_content} -------- User Question: {question} ---------- Response:"
    
    formatted_sources = source_formatter(reranked_results)
    
    # Get the answer from the LLM and extract the content
    output_message = llm(message)
    output = output_message.content
    
    return output, formatted_sources


def source_formatter(sources: List) -> str:
    """
    Format the sources for display.

    Args:
        sources (List): List of source documents.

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
    Create an instance of ChatOpenAI or return the provided instance.

    Args:
        llm_name (Union[str, ChatOpenAI]): The name of the LLM model or an instance of ChatOpenAI.

    Returns:
        ChatOpenAI: An instance of ChatOpenAI.
    """
    if not isinstance(llm_name, str):
        return llm_name
    else:
        llm = ChatOpenAI(model_name=llm_name)
    return llm


def hypothetical_document_embeddings(question: str, llm: ChatOpenAI) -> str:
    """
    Generate a hypothetical embedding for a question using the LLM.

    Args:
        question (str): The original question.
        llm (ChatOpenAI): The LLM instance to use for generating embeddings.

    Returns:
        str: The hypothetical embedding generated by the LLM.
    """
    message = f"{hypothetical_prompt} {question} :"
    output_message = llm(message)
    output = output_message.content
    print("output: ", output)
    return output
