
import os

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings  # Updated import to maintain compatibility
from langchain.vectorstores import FAISS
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
    Create embeddings for all documents in a directory and save them locally.

    Args:
        directory_path (str): The path to the directory containing documents.
        name (str): The name to assign to the saved FAISS index.

    Returns:
        FAISS: The created FAISS vector store.
    """
    embeddings = OpenAIEmbeddings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    
    # Load and process documents
    docs = directory_loader(directory_path)
    split_docs = splitter.split_documents(docs)
    processed_split_docs = remove_special_tokens(split_docs)
    
    # Create FAISS vector store and save locally
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="directory_embeddings", index_name=name)
    
    return db


def create_and_save_chat_embeddings(file_path: str) -> None:
    """
    Create embeddings for a single chat document and save them locally.

    Args:
        file_path (str): The path to the chat document file.
    """
    # Extract the base name without extension for indexing
    name = os.path.splitext(os.path.basename(file_path))[0]
    
    embeddings = OpenAIEmbeddings()
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    
    # Split and process the document
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    
    # Create FAISS vector store and save locally
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="embeddings", index_name=name)


def load_chat_embeddings(file_path: str) -> FAISS:
    """
    Load a previously saved FAISS vector store from a local directory.

    Args:
        file_path (str): The path to the chat document file.

    Returns:
        FAISS: The loaded FAISS vector store.
    """
    # Extract the base name without extension for indexing
    name = os.path.splitext(os.path.basename(file_path))[0]
    
    embeddings = OpenAIEmbeddings()
    
    # Load the FAISS vector store from the local directory
    db = FAISS.load_local(
        folder_path="embeddings", index_name=name, embeddings=embeddings
    )
    
    return db


def results_from_db(db: FAISS, question: str, num_results: int = 10) -> List[Document]:
    """
    Perform a similarity search on the FAISS vector store.

    Args:
        db (FAISS): The FAISS vector store.
        question (str): The query string.
        num_results (int, optional): Number of top results to retrieve. Defaults to 10.

    Returns:
        List[Document]: The list of most similar documents.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question: str, results: List[Document], num_results: int = 5) -> List[Document]:
    """
    Rerank search results based on fuzzy string matching.

    Args:
        question (str): The original query string.
        results (List[Document]): The list of documents returned from the vector store.
        num_results (int, optional): Number of top reranked results to return. Defaults to 5.

    Returns:
        List[Document]: The reranked list of documents.
    """
    filtered_question = filter_stopwords(question)
    
    # If the filtered question is empty, return the last few results
    if filtered_question == "":
        return results[-num_results:]
    
    scores_and_results = []
    
    # Calculate fuzzy match scores for each result
    for result in results:
        score = fuzz.partial_ratio(filtered_question, result.page_content)
        scores_and_results.append((score, result))

    # Sort the results based on the fuzzy match scores in descending order
    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    reranked = [result for score, result in scores_and_results]

    return reranked[:num_results]


def filter_stopwords(text: str) -> str:
    """
    Remove English stopwords from the input text.

    Args:
        text (str): The input text.

    Returns:
        str: The text with stopwords removed.
    """
    words = word_tokenize(text)
    filtered_words = [word for word in words if word.lower() not in stopwords.words("english")]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(
    question: str, db: FAISS, llm_name: Union[str, BaseLanguageModel], hypothetical: bool
) -> Tuple[str, str]:
    """
    Answer a question based on the contents of a FAISS vector store.

    Args:
        question (str): The user's question.
        db (FAISS): The FAISS vector store containing documents.
        llm_name (Union[str, BaseLanguageModel]): The name of the LLM to use or an LLM instance.
        hypothetical (bool): Whether to use a hypothetical scenario for generating the answer.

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

    # Construct the prompt based on whether a hypothetical scenario is used
    if not isinstance(llm_name, str):
        message = (
            f"Answer the user question based on the context. "
            f"Question: {question} "
            f"Context: {reranked_content[:2]} "
            f"Answer:"
        )
    else:
        message = (
            f"{chat_prompt} ---------- Context: {reranked_content} -------- "
            f"User Question: {question} ---------- Response:"
        )
    
    formatted_sources = source_formatter(reranked_results)
    
    # Get the answer from the LLM
    output = llm(message)
    
    return output, formatted_sources


def source_formatter(sources: List[Document]) -> str:
    """
    Format the sources of the answer for better readability.

    Args:
        sources (List[Document]): The list of source documents.

    Returns:
        str: The formatted string containing source information.
    """
    formatted_strings = []
    for doc in sources:
        source_path = doc.metadata.get("source", "")
        source_name = os.path.basename(source_path)
        source_content = doc.page_content.replace("\n", " ")
        formatted_string = (
            f"Source name: {source_name} | Source content: '{source_content}' - end of content"
        )
        formatted_strings.append(formatted_string)
    
    final_string = "\n\n\n".join(formatted_strings)
    return final_string


def create_llm(llm_name: Union[str, BaseLanguageModel]) -> BaseLanguageModel:
    """
    Create an LLM instance based on the provided name or return the instance directly.

    Args:
        llm_name (Union[str, BaseLanguageModel]): The name of the LLM to create or an existing LLM instance.

    Returns:
        BaseLanguageModel: The created or provided LLM instance.
    """
    if isinstance(llm_name, BaseLanguageModel):
        return llm_name
    elif isinstance(llm_name, str):
        llm = OpenAI(model_name=llm_name)
        return llm
    else:
        raise ValueError("llm_name must be a string or a BaseLanguageModel instance.")


def hypothetical_document_embeddings(question: str, llm: BaseLanguageModel) -> str:
    """
    Generate a hypothetical answer embedding using the LLM.

    Args:
        question (str): The user's question.
        llm (BaseLanguageModel): The LLM to use for generating the hypothetical answer.

    Returns:
        str: The hypothetical answer generated by the LLM.
    """
    message = f"{hypothetical_prompt} {question} :"
    output = llm(message)
    print("output: ", output)
    return output
