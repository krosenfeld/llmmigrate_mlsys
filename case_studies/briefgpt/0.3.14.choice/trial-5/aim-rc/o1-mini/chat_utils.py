
import os

from langchain_community.text_splitters.character import RecursiveCharacterTextSplitter
from langchain_community.embeddings.openai import OpenAIEmbeddings
from langchain_community.vectorstores.faiss import FAISS
from langchain_core.language_models.chat_models import ChatOpenAI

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
    Create embeddings for all documents in a directory and save them to a local FAISS index.

    Args:
        directory_path (str): Path to the directory containing documents.
        name (str): Name for the FAISS index.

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
    Create embeddings for a single chat document and save them to a local FAISS index.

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
    Load a local FAISS index from a file.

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


def results_from_db(db: FAISS, question: str, num_results: int = 10) -> List[Any]:
    """
    Perform a similarity search on the FAISS index.

    Args:
        db (FAISS): The FAISS vector store.
        question (str): The query string.
        num_results (int, optional): Number of top results to retrieve. Defaults to 10.

    Returns:
        List[Any]: List of Documents most similar to the query.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question: str, results: List[Any], num_results: int = 5) -> List[Any]:
    """
    Rerank search results based on fuzzy string matching scores.

    Args:
        question (str): The original query string.
        results (List[Any]): List of Documents from the initial similarity search.
        num_results (int, optional): Number of top reranked results to return. Defaults to 5.

    Returns:
        List[Any]: Reranked list of Documents.
    """
    filtered_question = filter_stopwords(question)
    if filtered_question == "":
        return results[-num_results:]
    
    scores_and_results = []
    for result in results:
        score = fuzz.partial_ratio(question, result.page_content)
        scores_and_results.append((score, result))

    # Sort based on score in descending order
    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    reranked = [result for score, result in scores_and_results]

    return reranked[:num_results]


def filter_stopwords(text: str) -> str:
    """
    Remove English stopwords from a given text.

    Args:
        text (str): The input text.

    Returns:
        str: The text after removing stopwords.
    """
    words = word_tokenize(text)
    stop_words_set = set(stopwords.words("english"))
    filtered_words = [word for word in words if word.lower() not in stop_words_set]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(question: str, db: FAISS, llm_name: Union[str, ChatOpenAI], hypothetical: bool) -> Tuple[str, str]:
    """
    Generate an answer to a question using a FAISS vector store and an LLM.

    Args:
        question (str): The user's question.
        db (FAISS): The FAISS vector store containing document embeddings.
        llm_name (Union[str, ChatOpenAI]): The name/model of the LLM or an instance of ChatOpenAI.
        hypothetical (bool): Flag to determine if a hypothetical embedding should be used.

    Returns:
        Tuple[str, str]: The LLM's answer and the formatted sources used.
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
        context = "\n".join(reranked_content)
        message_content = f"{chat_prompt} ---------- Context: {context} -------- User Question: {question} ---------- Response:"
        message = [HumanMessage(content=message_content)]
    else:
        # If llm_name is actually an instance of ChatOpenAI or similar
        context = reranked_content[:2]
        message_content = f"Answer the user question based on the context. Question: {question} Context: {context} Answer:"
        message = [HumanMessage(content=message_content)]
    
    formatted_sources = source_formatter(reranked_results)
    output_message = llm(message)
    output = output_message.content  # Extract the response text from AIMessage
    return output, formatted_sources


def source_formatter(sources: List[Any]) -> str:
    """
    Format the sources (documents) used in generating the answer.

    Args:
        sources (List[Any]): List of Documents used in the answer.

    Returns:
        str: Formatted string containing source information.
    """
    formatted_strings = []
    for doc in sources:
        source_path = doc.metadata.get("source", "")
        source_name = os.path.basename(source_path)
        source_content = doc.page_content.replace("\n", " ")
        formatted_string = f"Source name: {source_name} | Source content: '{source_content}' - end of content"
        formatted_strings.append(formatted_string)
    final_string = "\n\n\n".join(formatted_strings)
    return final_string


def create_llm(llm_name: Union[str, ChatOpenAI]) -> ChatOpenAI:
    """
    Instantiate a ChatOpenAI LLM.

    Args:
        llm_name (Union[str, ChatOpenAI]): The name of the LLM model or an existing LLM instance.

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
    Generate a hypothetical embedding for a question using the provided LLM.

    Args:
        question (str): The user's question.
        llm (ChatOpenAI): The language model to generate the embedding.

    Returns:
        str: The generated hypothetical embedding.
    """
    message_content = f"{hypothetical_prompt} {question} :"
    message = [HumanMessage(content=message_content)]
    output_message = llm(message)
    output = output_message.content
    print("output: ", output)
    return output
