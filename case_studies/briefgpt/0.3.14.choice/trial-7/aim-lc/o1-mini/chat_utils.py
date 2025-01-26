
import os

from langchain_community.text_splitters import RecursiveCharacterTextSplitter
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


def create_and_save_directory_embeddings(directory_path: str, name: str) -> FAISS:
    """
    Create embeddings for all documents in a directory and save them locally.

    Args:
        directory_path (str): Path to the directory containing documents.
        name (str): Name to assign to the saved index.

    Returns:
        FAISS: The FAISS vector store containing the embeddings.
    """
    embeddings = OpenAIEmbeddings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    
    # Load and process documents
    docs = directory_loader(directory_path)
    split_docs = splitter.split_documents(docs)
    processed_split_docs = remove_special_tokens(split_docs)
    
    # Create and save FAISS vector store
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
    
    # Load and process the document
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    
    # Create and save FAISS vector store
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="embeddings", index_name=name)


def load_chat_embeddings(file_path: str) -> FAISS:
    """
    Load a saved FAISS vector store based on the file path.

    Args:
        file_path (str): Path to the chat document used during saving.

    Returns:
        FAISS: The loaded FAISS vector store.
    """
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = OpenAIEmbeddings()
    
    # Load FAISS vector store
    db = FAISS.load_local(
        folder_path="embeddings",
        index_name=name,
        embeddings=embeddings
    )
    
    return db


def results_from_db(db: FAISS, question: str, num_results: int = 10) -> List[Document]:
    """
    Retrieve the most similar documents to a given question from the FAISS vector store.

    Args:
        db (FAISS): The FAISS vector store.
        question (str): The query question.
        num_results (int, optional): Number of top results to retrieve. Defaults to 10.

    Returns:
        List[Document]: A list of the most similar documents.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question: str, results: List[Document], num_results: int = 5) -> List[Document]:
    """
    Rerank search results based on fuzzy string matching.

    Args:
        question (str): The original query question.
        results (List[Document]): Initial search results.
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

    # Sort based on fuzzy matching scores in descending order
    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    reranked = [result for score, result in scores_and_results]

    return reranked[:num_results]


def filter_stopwords(text: str) -> str:
    """
    Remove stopwords from the input text.

    Args:
        text (str): The text to filter.

    Returns:
        str: Text with stopwords removed.
    """
    words = word_tokenize(text)
    stop_words = set(stopwords.words("english"))
    filtered_words = [word for word in words if word.lower() not in stop_words]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(question: str, db: FAISS, llm_name: Union[str, ChatOpenAI], hypothetical: bool) -> Tuple[str, str]:
    """
    Perform a question-answering operation using the FAISS vector store and an LLM.

    Args:
        question (str): The user's question.
        db (FAISS): The FAISS vector store containing document embeddings.
        llm_name (Union[str, ChatOpenAI]): The name of the LLM model or a pre-instantiated LLM.
        hypothetical (bool): Flag to determine if a hypothetical answer should be used.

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
        message = f"{chat_prompt} ---------- Context: {reranked_content} -------- User Question: {question} ---------- Response:"
    else:
        message = f"Answer the user question based on the context. Question: {question} Context: {reranked_content[:2]} Answer:"
    
    formatted_sources = source_formatter(reranked_results)
    output = llm(message)
    
    return output, formatted_sources


def source_formatter(sources: List[Document]) -> str:
    """
    Format the sources from search results for display.

    Args:
        sources (List[Document]): The list of source documents.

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
    Create an LLM instance based on the provided name or return the pre-instantiated LLM.

    Args:
        llm_name (Union[str, ChatOpenAI]): The name of the LLM model or a pre-instantiated LLM.

    Returns:
        ChatOpenAI: An instance of the LLM.
    """
    if isinstance(llm_name, str):
        llm = ChatOpenAI(model_name=llm_name)
    else:
        llm = llm_name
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
    output = llm(message)
    print("output:", output)
    return output
