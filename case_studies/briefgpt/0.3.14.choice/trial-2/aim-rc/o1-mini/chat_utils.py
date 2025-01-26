
import os

from langchain_text_splitters.character import RecursiveCharacterTextSplitter
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores.faiss import FAISS
from langchain.llms.openai import OpenAI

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
    Loads documents from a directory, splits them into chunks, processes them,
    creates embeddings, and saves the FAISS index locally.

    Args:
        directory_path (str): Path to the directory containing documents.
        name (str): Name to assign to the FAISS index.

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
    Loads a single document, splits it into chunks, processes them,
    creates embeddings, and saves the FAISS index locally.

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
    Loads a FAISS index from the local storage.

    Args:
        file_path (str): Path to the document file (used to determine index name).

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
    Performs a similarity search on the FAISS vector store.

    Args:
        db (FAISS): The FAISS vector store.
        question (str): The query string.
        num_results (int, optional): Number of top results to retrieve. Defaults to 10.

    Returns:
        List[Document]: The list of top matching documents.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question: str, results: List[Document], num_results: int = 5) -> List[Document]:
    """
    Reranks the search results based on fuzzy string matching.

    Args:
        question (str): The original query string.
        results (List[Document]): The initial list of search results.
        num_results (int, optional): Number of top reranked results to return. Defaults to 5.

    Returns:
        List[Document]: The reranked list of documents.
    """
    filtered_question = filter_stopwords(question)
    if not filtered_question:
        return results[-num_results:]
    
    scores_and_results = []
    for result in results:
        score = fuzz.partial_ratio(filtered_question, result.page_content)
        scores_and_results.append((score, result))

    # Sort based on the score in descending order
    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    reranked = [result for score, result in scores_and_results]

    return reranked[:num_results]


def filter_stopwords(text: str) -> str:
    """
    Removes English stopwords from the input text.

    Args:
        text (str): The input string.

    Returns:
        str: The filtered string without stopwords.
    """
    words = word_tokenize(text)
    stop_words = set(stopwords.words("english"))
    filtered_words = [word for word in words if word.lower() not in stop_words]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(question: str, db: FAISS, llm, hypothetical: bool) -> Tuple[str, str]:
    """
    Generates an answer to a question based on documents stored in the FAISS vector store.

    Args:
        question (str): The user's question.
        db (FAISS): The FAISS vector store containing document embeddings.
        llm: The language model to generate the answer.
        hypothetical (bool): Whether to use a hypothetical scenario for embeddings.

    Returns:
        Tuple[str, str]: The generated answer and the formatted sources.
    """
    if hypothetical:
        hypothetical_answer = hypothetical_document_embeddings(question, llm)
        results = results_from_db(db, hypothetical_answer)
    else:
        results = results_from_db(db, question)
    
    reranked_results = rerank_fuzzy_matching(question, results)
    reranked_content = [result.page_content for result in reranked_results]

    if isinstance(llm, OpenAI):
        message = f"{chat_prompt} ---------- Context: {reranked_content} -------- User Question: {question} ---------- Response:"
    else:
        message = f"Answer the user question based on the context. Question: {question} Context: {reranked_content[:2]} Answer:"
    
    formatted_sources = source_formatter(reranked_results)
    output = llm(message)
    return output, formatted_sources


def source_formatter(sources: List[Document]) -> str:
    """
    Formats the source documents for inclusion in the response.

    Args:
        sources (List[Document]): The list of source documents.

    Returns:
        str: A formatted string containing source information.
    """
    formatted_strings = []
    for doc in sources:
        source_name = os.path.basename(doc.metadata.get("source", "unknown"))
        source_content = doc.page_content.replace("\n", " ")
        formatted_string = f"Source name: {source_name} | Source content: '{source_content}' - end of content"
        formatted_strings.append(formatted_string)
    final_string = "\n\n\n".join(formatted_strings)
    return final_string


def create_llm(llm_name: Union[str, OpenAI]) -> OpenAI:
    """
    Creates an OpenAI language model instance.

    Args:
        llm_name (Union[str, OpenAI]): The name of the model or an existing LLM instance.

    Returns:
        OpenAI: The created or provided OpenAI language model.
    """
    if isinstance(llm_name, OpenAI):
        return llm_name
    else:
        llm = OpenAI(model_name=llm_name)
    return llm


def hypothetical_document_embeddings(question: str, llm: OpenAI) -> str:
    """
    Generates a hypothetical answer to a question using the LLM.

    Args:
        question (str): The user's question.
        llm (OpenAI): The language model to generate the hypothetical answer.

    Returns:
        str: The hypothetical answer generated by the LLM.
    """
    message = f"{hypothetical_prompt} {question} :"
    output = llm(message)
    print("output: ", output)
    return output
