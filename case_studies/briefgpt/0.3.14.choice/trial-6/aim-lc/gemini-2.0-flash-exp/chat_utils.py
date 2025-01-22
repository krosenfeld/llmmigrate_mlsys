
import os
from typing import List, Tuple, Union

from fuzzywuzzy import fuzz
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.language_models import BaseLLM
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAI


nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)


def create_and_save_directory_embeddings(
    directory_path: str, name: str
) -> FAISS:
    """Creates embeddings for all documents in a directory and saves them."""
    embeddings = OpenAIEmbeddings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = directory_loader(directory_path)
    split_docs = splitter.split_documents(docs)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="directory_embeddings", index_name=name)
    return db


def create_and_save_chat_embeddings(file_path: str) -> None:
    """Creates embeddings for a single document and saves them."""
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = OpenAIEmbeddings()
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="embeddings", index_name=name)


def load_chat_embeddings(file_path: str) -> FAISS:
    """Loads embeddings from a local directory."""
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = OpenAIEmbeddings()
    db = FAISS.load_local(
        folder_path="embeddings", index_name=name, embeddings=embeddings
    )
    return db


def results_from_db(db: FAISS, question: str, num_results: int = 10) -> List[Document]:
    """Searches a FAISS database for similar documents."""
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(
    question: str, results: List[Document], num_results: int = 5
) -> List[Document]:
    """Reranks search results using fuzzy matching."""
    filtered_question = filter_stopwords(question)
    if not filtered_question:
        return results[-5:]
    scores_and_results = []
    for result in results:
        score = fuzz.partial_ratio(question, result.page_content)
        scores_and_results.append((score, result))
    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    reranked = [result for _, result in scores_and_results]
    return reranked[:num_results]


def filter_stopwords(question: str) -> str:
    """Filters out stopwords from a question."""
    words = word_tokenize(question)
    filtered_words = [word for word in words if word not in stopwords.words("english")]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(
    question: str, db: FAISS, llm_name: Union[str, BaseLLM], hypothetical: bool
) -> Tuple[str, str]:
    """Answers a question using a FAISS database and a language model."""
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
    output = llm.invoke(message)
    return output, formatted_sources


def source_formatter(sources: List[Document]) -> str:
    """Formats document sources into a string."""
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
    """Creates a language model instance."""
    if isinstance(llm_name, str):
        llm = OpenAI(model_name=llm_name)
    else:
        llm = llm_name
    return llm


def hypothetical_document_embeddings(question: str, llm: BaseLLM) -> str:
    """Generates a hypothetical document embedding."""
    message = f"{hypothetical_prompt} {question} :"
    output = llm.invoke(message)
    print("output: ", output)
    return output


def doc_loader(file_path: str) -> List[Document]:
    """Loads a document from a file path."""
    loader = TextLoader(file_path)
    doc = loader.load()
    return doc


def remove_special_tokens(docs: List[Document]) -> List[Document]:
    """Removes special tokens from document content."""
    for doc in docs:
        doc.page_content = doc.page_content.replace("\n", " ").replace("\t", " ")
    return docs


def directory_loader(directory_path: str) -> List[Document]:
    """Loads all documents from a directory."""
    loader = DirectoryLoader(directory_path, glob="**/*.txt")
    docs = loader.load()
    return docs
