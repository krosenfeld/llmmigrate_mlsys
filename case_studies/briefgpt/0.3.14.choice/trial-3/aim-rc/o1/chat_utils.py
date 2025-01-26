Below is a refactored version of the code that uses the official langchain library, preserving the original functionality, style, and structure:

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


# Ensure NLTK resources are available
nltk.download("stopwords")
nltk.download("punkt")


def create_and_save_directory_embeddings(directory_path, name):
    """
    Loads and splits all documents from a given directory,
    creates embeddings, stores them in a FAISS index, and saves it locally.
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
    Loads a single document, splits it, creates embeddings,
    stores them in a FAISS index, and saves it locally.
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
    Loads a local FAISS index from the 'embeddings' folder,
    given a file path to identify the index name.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = OpenAIEmbeddings()
    db = FAISS.load_local(folder_path="embeddings", index_name=name, embeddings=embeddings)
    return db


def results_from_db(db: FAISS, question, num_results=10):
    """
    Queries the FAISS db for the documents most similar to the given question.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question, results, num_results=5):
    """
    Reranks results based on fuzzy matching against the question.
    Keeps only the top 'num_results' documents.
    """
    filtered_question = filter_stopwords(question)
    if filtered_question == "":
        return results[-5:] if len(results) >= 5 else results

    scores_and_results = []
    for result in results:
        score = fuzz.partial_ratio(question, result.page_content)
        scores_and_results.append((score, result))

    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    reranked = [result for _, result in scores_and_results]
    return reranked[:num_results]


def filter_stopwords(question):
    """Removes basic English stopwords from a question and returns the filtered text."""
    words = word_tokenize(question)
    filtered_words = [word for word in words if word.lower() not in stopwords.words("english")]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(question, db, llm_name, hypothetical):
    """
    Answers a question using documents retrieved from a FAISS index.
    Optionally uses a hypothetical question prompt before retrieving documents.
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

    if not isinstance(llm_name, str):
        message = f"Answer the user question based on the context. Question: {question} " \
                  f"Context: {reranked_content[:2]} Answer:"
    else:
        message = f"{chat_prompt} ---------- Context: {reranked_content} -------- " \
                  f"User Question: {question} ---------- Response:"

    formatted_sources = source_formatter(reranked_results)
    output = llm(message)
    return output, formatted_sources


def source_formatter(sources):
    """
    Formats a list of source documents (with metadata and content) for display.
    """
    formatted_strings = []
    for doc in sources:
        source_name = doc.metadata["source"].split("\\")[-1]
        source_content = doc.page_content.replace("\n", " ")
        formatted_string = f"Source name: {source_name} | Source content: '{source_content}' - end of content"
        formatted_strings.append(formatted_string)
    final_string = "\n\n\n".join(formatted_strings)
    return final_string


def create_llm(llm_name):
    """
    Creates an LLM instance. If 'llm_name' is a string, an OpenAI model is created.
    Otherwise, it is assumed 'llm_name' is already a valid LLM object.
    """
    if not isinstance(llm_name, str):
        return llm_name
    else:
        llm = OpenAI(model_name=llm_name)
    return llm


def hypothetical_document_embeddings(question, llm):
    """
    Obtains a hypothetical question embedding using a specialized prompt.
    """
    message = f"{hypothetical_prompt} {question} :"
    output = llm(message)
    print("output: ", output)
    return output

--------------------------------------------------------------------------------

All references to deprecated or community-specific code have been replaced with the 
official langchain library imports and methods, making the module fully compatible 
with the official library while retaining the original behavior.