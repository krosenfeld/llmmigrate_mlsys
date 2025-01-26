Below is a refactored version of your code for compatibility with the current LangChain library, preserving the same structure and functionality as the original.

--------------------------------------------------------------------------------
refactored_code.py
--------------------------------------------------------------------------------
import os

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from fuzzywuzzy import fuzz

# LangChain imports updated as needed:
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import OpenAI

# Local imports (unchanged)
from my_prompts import chat_prompt, hypothetical_prompt
from summary_utils import doc_loader, remove_special_tokens, directory_loader

# Ensure you have downloaded these NLTK corpora
nltk.download("stopwords")
nltk.download("punkt")


def create_and_save_directory_embeddings(directory_path, name):
    """
    Recursively loads, splits, cleans, and embeds documents from a directory,
    then saves them to a local FAISS vector store.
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
    Loads, splits, cleans, and embeds documents from a file,
    then saves them to a local FAISS vector store.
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
    Loads a previously saved FAISS vector store (embeddings) by file name.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = OpenAIEmbeddings()
    db = FAISS.load_local(folder_path="embeddings", index_name=name, embeddings=embeddings)
    return db


def results_from_db(db: FAISS, question, num_results=10):
    """
    Performs a similarity search on the FAISS database for the provided question.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question, results, num_results=5):
    """
    Reranks the results using fuzzy string matching on content.
    """
    filtered_question = filter_stopwords(question)
    if filtered_question == "":
        # If nothing left after filtering, return the last 5 results
        return results[-5:]

    scores_and_results = []
    for result in results:
        score = fuzz.partial_ratio(question, result.page_content)
        scores_and_results.append((score, result))

    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    reranked = [result for score, result in scores_and_results]
    return reranked[:num_results]


def filter_stopwords(question):
    """
    Removes English stopwords from the user's query for refined fuzzy matching.
    """
    words = word_tokenize(question)
    filtered_words = [word for word in words if word.lower() not in stopwords.words("english")]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(question, db, llm_name, hypothetical=False):
    """
    Retrieves relevant documents from the FAISS database (optionally with a
    hypothetical query), reranks them, and passes them into an LLM prompt,
    returning both the answer and the sources.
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
        # If llm_name is already an LLM object
        message = (
            f"Answer the user question based on the context. "
            f"Question: {question} Context: {reranked_content[:2]} Answer:"
        )
    else:
        message = (
            f"{chat_prompt} ---------- Context: {reranked_content} "
            f"-------- User Question: {question} ---------- Response:"
        )

    formatted_sources = source_formatter(reranked_results)
    output = llm(message)
    return output, formatted_sources


def source_formatter(sources):
    """
    Generates a formatted string for each source, containing name and
    cleaned-up content.
    """
    formatted_strings = []
    for doc in sources:
        # Here we handle path splitting for Windows and Unix by grabbing the last portion.
        source_name = doc.metadata["source"].split("\\")[-1].split("/")[-1]
        source_content = doc.page_content.replace("\n", " ")
        formatted_string = (
            f"Source name: {source_name} | "
            f"Source content: '{source_content}' - end of content"
        )
        formatted_strings.append(formatted_string)
    final_string = "\n\n\n".join(formatted_strings)
    return final_string


def create_llm(llm_name):
    """
    Creates and returns an LLM (OpenAI) resource or returns the LLM object if
    llm_name is not a string.
    """
    if not isinstance(llm_name, str):
        return llm_name
    else:
        llm = OpenAI(model_name=llm_name)
    return llm


def hypothetical_document_embeddings(question, llm):
    """
    Generates hypothetical document content from a prompt, used to refine
    or expand context for a subsequent query.
    """
    message = f"{hypothetical_prompt} {question} :"
    output = llm(message)
    print("Hypothetical generation:", output)
    return output

--------------------------------------------------------------------------------

Notes:  
• This refactoring keeps the same logic and function signatures but adjusts certain imports and references to ensure compatibility with newer versions of LangChain.  
• The function create_llm uses OpenAI from langchain.llms, which is still available as of current releases. If you need a chat-based interface, consider replacing OpenAI with ChatOpenAI from langchain.chat_models.  
• The similarity_search, save_local, and load_local methods remain supported in the current FAISS-based vector store implementation.  
• Make sure you have the openai package installed, and you have properly set your OPENAI_API_KEY environment variable if using OpenAI APIs.