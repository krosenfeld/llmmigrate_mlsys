
import os

from langchain_text_splitters.character import RecursiveCharacterTextSplitter
from langchain_community.embeddings.openai import OpenAIEmbeddings
from langchain_community.vectorstores.faiss import FAISS
from langchain_community.chat_models.openai import ChatOpenAI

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
    Create embeddings for all documents in a directory and save the FAISS index locally.

    Args:
        directory_path (str): Path to the directory containing documents.
        name (str): Name for the FAISS index file.

    Returns:
        FAISS: The created FAISS vector store.
    """
    embeddings = OpenAIEmbeddings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    
    # Load documents from the directory
    docs = directory_loader(directory_path)
    
    # Split documents into smaller chunks
    split_docs = splitter.split_documents(docs)
    
    # Remove special tokens from the split documents
    processed_split_docs = remove_special_tokens(split_docs)
    
    # Extract texts and metadata from documents
    texts = [doc.page_content for doc in processed_split_docs]
    metadatas = [doc.metadata for doc in processed_split_docs]
    
    # Create FAISS vector store from texts and embeddings
    db = FAISS.from_texts(texts, embeddings, metadatas=metadatas)
    
    # Save the FAISS index locally
    db.save_local(folder_path="directory_embeddings", index_name=name)
    
    return db


def create_and_save_chat_embeddings(file_path: str) -> None:
    """
    Create embeddings for a single chat document and save the FAISS index locally.

    Args:
        file_path (str): Path to the chat document file.
    """
    # Extract the base name without extension for the index name
    name = os.path.splitext(os.path.basename(file_path))[0]
    
    embeddings = OpenAIEmbeddings()
    
    # Load the document
    doc = doc_loader(file_path)
    
    # Initialize the text splitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    
    # Split the document into smaller chunks
    split_docs = splitter.split_documents(doc)
    
    # Remove special tokens from the split documents
    processed_split_docs = remove_special_tokens(split_docs)
    
    # Extract texts and metadata from documents
    texts = [doc.page_content for doc in processed_split_docs]
    metadatas = [doc.metadata for doc in processed_split_docs]
    
    # Create FAISS vector store from texts and embeddings
    db = FAISS.from_texts(texts, embeddings, metadatas=metadatas)
    
    # Save the FAISS index locally
    db.save_local(folder_path="embeddings", index_name=name)


def load_chat_embeddings(file_path: str) -> FAISS:
    """
    Load a FAISS index from the local storage.

    Args:
        file_path (str): Path to the chat document file used during embedding creation.

    Returns:
        FAISS: The loaded FAISS vector store.
    """
    # Extract the base name without extension for the index name
    name = os.path.splitext(os.path.basename(file_path))[0]
    
    embeddings = OpenAIEmbeddings()
    
    # Load the FAISS index from local storage
    db = FAISS.load_local(
        folder_path="embeddings", index_name=name, embeddings=embeddings
    )
    
    return db


def results_from_db(db: FAISS, question: str, num_results: int = 10) -> List[Any]:
    """
    Perform a similarity search in the FAISS vector store.

    Args:
        db (FAISS): The FAISS vector store.
        question (str): The query string.
        num_results (int, optional): Number of top results to retrieve. Defaults to 10.

    Returns:
        List[Any]: List of documents similar to the query.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question: str, results: List[Any], num_results: int = 5) -> List[Any]:
    """
    Rerank search results based on fuzzy string matching.

    Args:
        question (str): The original query string.
        results (List[Any]): List of search results.
        num_results (int, optional): Number of top reranked results to return. Defaults to 5.

    Returns:
        List[Any]: Reranked list of documents.
    """
    filtered_question = filter_stopwords(question)
    if not filtered_question:
        return results[:num_results]
    
    scores_and_results = []
    for result in results:
        score = fuzz.partial_ratio(filtered_question.lower(), result.page_content.lower())
        scores_and_results.append((score, result))

    # Sort results based on fuzzy matching score in descending order
    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    
    # Extract the top `num_results` documents
    reranked = [result for score, result in scores_and_results[:num_results]]

    return reranked


def filter_stopwords(question: str) -> str:
    """
    Remove stopwords from the input question.

    Args:
        question (str): The original query string.

    Returns:
        str: The filtered query string without stopwords.
    """
    words = word_tokenize(question)
    stop_words = set(stopwords.words("english"))
    filtered_words = [word for word in words if word.lower() not in stop_words]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(question: str, db: FAISS, llm_name: Union[str, ChatOpenAI], hypothetical: bool) -> Tuple[str, str]:
    """
    Generate an answer to the question based on the FAISS vector store and LLM.

    Args:
        question (str): The user's question.
        db (FAISS): The FAISS vector store containing document embeddings.
        llm_name (Union[str, ChatOpenAI]): The name of the LLM to use or an instance of ChatOpenAI.
        hypothetical (bool): Whether to use a hypothetical embedding for the question.

    Returns:
        Tuple[str, str]: The generated answer and the formatted sources.
    """
    llm = create_llm(llm_name)
    if hypothetical:
        hypothetical_answer = hypothetical_document_embeddings(question, llm)
        results = results_from_db(db, hypothetical_answer)
    else:
        results = results_from_db(db, question)
    
    reranked_results = rerank_fuzzy_matching(question, results)
    reranked_content = [result.page_content for result in reranked_results]

    if not isinstance(llm_name, str):
        # If llm_name is an instance of ChatOpenAI or another model
        message = f"Answer the user question based on the context. Question: {question} Context: {reranked_content[:2]} Answer:"
        messages = [HumanMessage(content=message)]
    else:
        # If llm_name is a string, use predefined chat_prompt
        context = "\n\n".join(reranked_content)
        message_content = f"{chat_prompt} ---------- Context: {context} -------- User Question: {question} ---------- Response:"
        messages = [HumanMessage(content=message_content)]
    
    formatted_sources = source_formatter(reranked_results)
    
    # Generate the answer using the LLM
    output_message = llm.invoke(messages)
    output = output_message.content

    return output, formatted_sources


def source_formatter(sources: List[Any]) -> str:
    """
    Format the sources for inclusion in the final answer.

    Args:
        sources (List[Any]): List of source documents.

    Returns:
        str: Formatted string of sources.
    """
    formatted_strings = []
    for doc in sources:
        source_path = doc.metadata.get("source", "unknown")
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
        llm_name (Union[str, ChatOpenAI]): The name of the model or an existing LLM instance.

    Returns:
        ChatOpenAI: An instance of the ChatOpenAI LLM.
    """
    if not isinstance(llm_name, str):
        return llm_name
    else:
        llm = ChatOpenAI(model_name=llm_name)
    return llm


def hypothetical_document_embeddings(question: str, llm: ChatOpenAI) -> str:
    """
    Generate a hypothetical embedding for the question using the LLM.

    Args:
        question (str): The user's question.
        llm (ChatOpenAI): The LLM instance to use.

    Returns:
        str: The hypothetical embedding generated by the LLM.
    """
    message = f"{hypothetical_prompt} {question} :"
    messages = [HumanMessage(content=message)]
    output_message = llm.invoke(messages)
    output = output_message.content
    print("output: ", output)
    return output
