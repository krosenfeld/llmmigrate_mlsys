
import os

from langchain_community.text_splitters.character import RecursiveCharacterTextSplitter
from langchain_community.embeddings.openai import OpenAIEmbeddings
from langchain_community.vectorstores.faiss import FAISS
from langchain_community.chat_models.openai import OpenAI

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
    """Create and save directory embeddings to a local FAISS index.

    Args:
        directory_path (str): Path to the directory containing documents.
        name (str): Name for the FAISS index.

    Returns:
        FAISS: FAISS vector store instance.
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
    """Create and save chat embeddings to a local FAISS index.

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
    """Load chat embeddings from a local FAISS index.

    Args:
        file_path (str): Path to the document file.

    Returns:
        FAISS: Loaded FAISS vector store instance.
    """
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = OpenAIEmbeddings()
    db = FAISS.load_local(
        folder_path="embeddings", index_name=name, embeddings=embeddings
    )
    return db


def results_from_db(db: FAISS, question: str, num_results: int = 10) -> List[Document]:
    """Retrieve similar documents from the FAISS vector store.

    Args:
        db (FAISS): FAISS vector store instance.
        question (str): Query question.
        num_results (int, optional): Number of results to retrieve. Defaults to 10.

    Returns:
        List[Document]: List of similar documents.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(
    question: str, results: List[Document], num_results: int = 5
) -> List[Document]:
    """Rerank search results based on fuzzy string matching.

    Args:
        question (str): Original query question.
        results (List[Document]): Initial search results.
        num_results (int, optional): Number of results to return after reranking. Defaults to 5.

    Returns:
        List[Document]: Reranked list of documents.
    """
    filtered_question = filter_stopwords(question)
    if not filtered_question:
        return results[-5:]
    
    scores_and_results = [
        (fuzz.partial_ratio(question, result.page_content), result)
        for result in results
    ]
    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    reranked = [result for score, result in scores_and_results]
    return reranked[:num_results]


def filter_stopwords(text: str) -> str:
    """Remove stopwords from the input text.

    Args:
        text (str): Input text.

    Returns:
        str: Text after removing stopwords.
    """
    words = word_tokenize(text)
    filtered_words = [
        word for word in words if word.lower() not in stopwords.words("english")
    ]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(
    question: str, db: FAISS, llm_name: Union[str, OpenAI], hypothetical: bool
) -> Tuple[str, str]:
    """Generate an answer to the question based on the FAISS vector store.

    Args:
        question (str): The user's question.
        db (FAISS): FAISS vector store instance.
        llm_name (Union[str, OpenAI]): Name of the LLM model or an OpenAI instance.
        hypothetical (bool): Whether to use a hypothetical embedding.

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
    """Format the sources for display.

    Args:
        sources (List[Document]): List of documents.

    Returns:
        str: Formatted string of sources.
    """
    formatted_strings = []
    for doc in sources:
        source_name = os.path.basename(doc.metadata.get("source", "unknown"))
        source_content = doc.page_content.replace("\n", " ")
        formatted_string = (
            f"Source name: {source_name} | Source content: '{source_content}' - end of content"
        )
        formatted_strings.append(formatted_string)
    final_string = "\n\n\n".join(formatted_strings)
    return final_string


def create_llm(llm_name: Union[str, OpenAI]) -> OpenAI:
    """Create an OpenAI LLM instance.

    Args:
        llm_name (Union[str, OpenAI]): Model name or an existing OpenAI instance.

    Returns:
        OpenAI: OpenAI LLM instance.
    """
    if not isinstance(llm_name, str):
        return llm_name
    else:
        llm = OpenAI(model_name=llm_name)
    return llm


def hypothetical_document_embeddings(question: str, llm: OpenAI) -> str:
    """Generate hypothetical embeddings using the LLM.

    Args:
        question (str): The question to generate embeddings for.
        llm (OpenAI): OpenAI LLM instance.

    Returns:
        str: Hypothetical embedding.
    """
    message = f"{hypothetical_prompt} {question} :"
    output = llm(message)
    print("output: ", output)
    return output
