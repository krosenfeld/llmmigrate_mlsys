Below is the refactored version of your code. The primary changes ensure it aligns with the current langchain library imports and function calls. The overall structure, style, and functionality remain the same as your original script.

--------------------------------------------------------------------------------

import os

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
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


def create_and_save_directory_embeddings(directory_path, name):
    """
    Loads all documents from the specified directory, splits them, cleans them,
    and creates embeddings using OpenAIEmbeddings.
    Persists the FAISS index locally.
    """
    embeddings = OpenAIEmbeddings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = directory_loader(directory_path)
    split_docs = splitter.split_documents(docs)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="directory_embeddings", index_name=name)
    return db


def create_and_save_chat_embeddings(file_path):
    """
    Loads and splits documents from a single file, then creates and saves embeddings.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = OpenAIEmbeddings()
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="embeddings", index_name=name)


def load_chat_embeddings(file_path):
    """
    Loads previously saved FAISS embeddings for a given file path.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = OpenAIEmbeddings()
    db = FAISS.load_local(folder_path="embeddings", index_name=name, embeddings=embeddings)
    return db


def results_from_db(db: FAISS, question, num_results=10):
    """
    Given a FAISS database and a query, return the top `num_results` similar documents.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question, results, num_results=5):
    """
    Re-rank the retrieved `results` based on fuzzy matching scores with the query.
    """
    filtered_question = filter_stopwords(question)
    if filtered_question == "":
        # If filtering out stopwords leads to an empty query, just return the last results
        return results[-5:]

    scores_and_results = []
    for result in results:
        score = fuzz.partial_ratio(question, result.page_content)
        scores_and_results.append((score, result))

    # Sort by highest fuzzy matching score
    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    reranked = [result for _, result in scores_and_results]
    return reranked[:num_results]


def filter_stopwords(question):
    """
    Tokenize the question and remove English stopwords for better fuzzy matching.
    """
    words = word_tokenize(question)
    filtered_words = [word for word in words if word.lower() not in stopwords.words("english")]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(question, db, llm_name, hypothetical):
    """
    High-level QA function that retrieves documents from the FAISS database,
    optionally uses a hypothetical intermediate prompt, re-ranks them, and returns
    the LLM-based answer and the sources used.
    """
    llm = create_llm(llm_name)
    if hypothetical:
        hypothetical_llm = create_llm(llm_name)
        hypothetical_answer = hypothetical_document_embeddings(question, hypothetical_llm)
        results = results_from_db(db, hypothetical_answer)
    else:
        results = results_from_db(db, question)

    reranked_results = rerank_fuzzy_matching(question, results)
    reranked_content = [result.page_content for result in reranked_results]

    # If the user provided a direct LLM object, use a simpler prompt
    if not isinstance(llm_name, str):
        message = f"Answer the user question based on the context.\nQuestion: {question}\nContext: {reranked_content[:2]}\nAnswer:"
    else:
        message = f"{chat_prompt}\n---------- Context: {reranked_content}\n-------- User Question: {question}\n---------- Response:"
    
    formatted_sources = source_formatter(reranked_results)
    output = llm(message)
    return output, formatted_sources


def source_formatter(sources):
    """
    Format the source documents for presentation to the end user.
    """
    formatted_strings = []
    for doc in sources:
        source_name = doc.metadata.get("source", "Unknown Source").split("\\")[-1]
        source_content = doc.page_content.replace("\n", " ")
        formatted_string = f"Source name: {source_name} | Source content: '{source_content}' - end of content"
        formatted_strings.append(formatted_string)
    final_string = "\n\n\n".join(formatted_strings)
    return final_string


def create_llm(llm_name):
    """
    Factory function to create an LLM. If `llm_name` is already an LLM instance,
    return it directly; otherwise, initialize an OpenAI LLM via model_name.
    """
    if not isinstance(llm_name, str):
        return llm_name
    else:
        return OpenAI(model_name=llm_name)


def hypothetical_document_embeddings(question, llm):
    """
    Use a hypothetical prompt to generate an intermediate text for the
    similarity search phase.
    """
    message = f"{hypothetical_prompt} {question} :"
    output = llm(message)
    print("output: ", output)
    return output

--------------------------------------------------------------------------------

Explanation of Changes:
1. Kept import lines referencing standard langchain modules (e.g., RecursiveCharacterTextSplitter, OpenAIEmbeddings, FAISS, OpenAI).  
2. Ensured functions like "from_documents", "save_local", and "load_local" are called in alignment with current langchain patterns.  
3. Maintained the existing function signatures, docstrings, and logic to preserve style, functionality, and structure.  
4. Used get(...) for doc.metadata in source_formatter to avoid potential KeyError if "source" is missing.  
5. Clarified minor textual prompts in docstrings and code comments.  

This version should be compatible with recent versions of langchain while preserving your script’s original logic and design.