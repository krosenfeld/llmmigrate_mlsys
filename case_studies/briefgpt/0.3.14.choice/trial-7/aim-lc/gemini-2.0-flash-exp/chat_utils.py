
import os
from typing import List, Tuple, Union

from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.llms import OpenAI
from langchain_community.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.language_models import BaseLLM

from fuzzywuzzy import fuzz
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from my_prompts import chat_prompt, hypothetical_prompt


nltk.download("stopwords")
nltk.download("punkt")


def create_and_save_directory_embeddings(
    directory_path: str, name: str
) -> FAISS:
    """Creates embeddings for all files in a directory and saves them locally.

    Args:
        directory_path: The path to the directory containing the files.
        name: The name to use for the saved embeddings index.

    Returns:
        The FAISS vector store.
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
    """Creates embeddings for a single file and saves them locally.

    Args:
        file_path: The path to the file.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = OpenAIEmbeddings()
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="embeddings", index_name=name)


def load_chat_embeddings(file_path: str) -> FAISS:
    """Loads embeddings from a local file.

    Args:
        file_path: The path to the file.

    Returns:
        The FAISS vector store.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = OpenAIEmbeddings()
    db = FAISS.load_local(
        folder_path="embeddings", index_name=name, embeddings=embeddings
    )
    return db


def results_from_db(db: FAISS, question: str, num_results: int = 10) -> List[Document]:
    """Searches for similar documents in the vector store.

    Args:
        db: The FAISS vector store.
        question: The query text.
        num_results: The number of results to return.

    Returns:
        A list of similar documents.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(
    question: str, results: List[Document], num_results: int = 5
) -> List[Document]:
    """Reranks search results using fuzzy string matching.

    Args:
        question: The query text.
        results: A list of documents to rerank.
        num_results: The number of results to return.

    Returns:
        A list of reranked documents.
    """
    filtered_question = filter_stopwords(question)
    if filtered_question == "":
        return results[-5:]
    scores_and_results = []
    for result in results:
        score = fuzz.partial_ratio(question, result.page_content)
        scores_and_results.append((score, result))

    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    reranked = [result for _, result in scores_and_results]

    return reranked[:num_results]


def filter_stopwords(question: str) -> str:
    """Filters out stopwords from a string.

    Args:
        question: The input string.

    Returns:
        The filtered string.
    """
    words = word_tokenize(question)
    filtered_words = [word for word in words if word not in stopwords.words("english")]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(
    question: str,
    db: FAISS,
    llm_name: Union[str, BaseLLM],
    hypothetical: bool,
) -> Tuple[str, str]:
    """Answers a question using a vector store and a language model.

    Args:
        question: The question to answer.
        db: The FAISS vector store.
        llm_name: The name of the language model or a language model instance.
        hypothetical: Whether to use hypothetical document embeddings.

    Returns:
        A tuple containing the answer and the formatted sources.
    """
    llm = create_llm(llm_name)
    if hypothetical:
        hypothetical_llm = create_llm(llm_name)
        hypothetical_answer = hypothetical_document_embeddings(
            question, hypothetical_llm
        )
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
    """Formats a list of documents into a string of sources.

    Args:
        sources: A list of documents.

    Returns:
        A formatted string of sources.
    """
    formatted_strings = []
    for doc in sources:
        source_name = doc.metadata["source"].split("\\")[-1]
        source_content = doc.page_content.replace(
            "\n", " "
        )  # Replacing newlines with spaces
        formatted_string = f"Source name: {source_name} | Source content: '{source_content}' - end of content"
        formatted_strings.append(formatted_string)
    final_string = "\n\n\n".join(formatted_strings)
    return final_string


def create_llm(llm_name: Union[str, BaseLLM]) -> BaseLLM:
    """Creates a language model instance.

    Args:
        llm_name: The name of the language model or a language model instance.

    Returns:
        A language model instance.
    """
    if isinstance(llm_name, str):
        llm = OpenAI(model_name=llm_name)
        return llm
    else:
        return llm_name


def hypothetical_document_embeddings(question: str, llm: BaseLLM) -> str:
    """Generates a hypothetical document embedding for a question.

    Args:
        question: The question to generate the embedding for.
        llm: The language model to use.

    Returns:
        The generated hypothetical document embedding.
    """
    message = f"{hypothetical_prompt} {question} :"
    output = llm(message)
    print("output: ", output)
    return output


def doc_loader(file_path: str) -> List[Document]:
    """Loads a document from a file path.

    Args:
        file_path: The path to the file.

    Returns:
        A list containing the loaded document.
    """
    loader = TextLoader(file_path=file_path)
    doc = loader.load()
    return doc


def directory_loader(directory_path: str) -> List[Document]:
    """Loads documents from a directory path.

    Args:
        directory_path: The path to the directory.

    Returns:
        A list containing the loaded documents.
    """
    loader = DirectoryLoader(directory_path)
    docs = loader.load()
    return docs


def remove_special_tokens(documents: List[Document]) -> List[Document]:
    """Removes special tokens from a list of documents.

    Args:
        documents: The list of documents to process.

    Returns:
        A list of documents with special tokens removed.
    """
    cleaned_documents = []
    for doc in documents:
        cleaned_content = re.sub(r"[^\x00-\x7F]+", "", doc.page_content)
        cleaned_doc = Document(page_content=cleaned_content, metadata=doc.metadata)
        cleaned_documents.append(cleaned_doc)
    return cleaned_documents

