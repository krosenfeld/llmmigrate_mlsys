
import os

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain import OpenAI

from fuzzywuzzy import fuzz

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from my_prompts import chat_prompt, hypothetical_prompt

from summary_utils import doc_loader, remove_special_tokens, directory_loader

nltk.download("stopwords")
nltk.download("punkt")


def create_and_save_directory_embeddings(directory_path, name):
    # Initialize embeddings and text splitter
    embeddings = OpenAIEmbeddings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

    # Load and process documents
    docs = directory_loader(directory_path)
    split_docs = splitter.split_documents(docs)
    processed_split_docs = remove_special_tokens(split_docs)

    # Create FAISS index and save locally
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="directory_embeddings", index_name=name)
    return db


def create_and_save_chat_embeddings(file_path):
    # Extract filename without extension for index name
    name = os.path.splitext(os.path.basename(file_path))[0]

    # Initialize embeddings and text splitter
    embeddings = OpenAIEmbeddings()
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

    # Split and process documents
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)

    # Create FAISS index and save locally
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="embeddings", index_name=name)


def load_chat_embeddings(file_path):
    # Extract filename without extension for index name
    name = os.path.splitext(os.path.basename(file_path))[0]

    # Load FAISS index from local storage
    embeddings = OpenAIEmbeddings()
    db = FAISS.load_local(folder_path="embeddings", index_name=name, embeddings=embeddings)
    return db


def results_from_db(db: FAISS, question, num_results=10):
    # Perform a similarity search on the database
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question, results, num_results=5):
    # Filter stopwords from the question
    filtered_question = filter_stopwords(question)
    if not filtered_question:
        return results[-5:]

    # Calculate fuzzy matching scores and rerank results
    scores_and_results = [(fuzz.partial_ratio(question, result.page_content), result) for result in results]
    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    reranked = [result for _, result in scores_and_results]

    return reranked[:num_results]


def filter_stopwords(question):
    # Tokenize and filter stopwords from the question
    words = word_tokenize(question)
    return " ".join(word for word in words if word not in stopwords.words("english"))


def qa_from_db(question, db, llm_name, hypothetical):
    # Create LLM instance
    llm = create_llm(llm_name)

    # Generate hypothetical answer if required
    if hypothetical:
        hypothetical_llm = create_llm(llm_name)
        hypothetical_answer = hypothetical_document_embeddings(question, hypothetical_llm)
        results = results_from_db(db, hypothetical_answer)
    else:
        results = results_from_db(db, question)

    # Rerank and format the results
    reranked_results = rerank_fuzzy_matching(question, results)
    reranked_content = [result.page_content for result in reranked_results]

    # Formulate the message for LLM and get the output
    if isinstance(llm_name, str):
        message = f"{chat_prompt} ---------- Context: {reranked_content} -------- User Question: {question} ---------- Response:"
    else:
        message = f"Answer the user question based on the context. Question: {question} Context: {reranked_content[:2]} Answer:"

    output = llm(message)
    formatted_sources = source_formatter(reranked_results)
    return output, formatted_sources


def source_formatter(sources):
    # Format the sources for display
    formatted_strings = [
        f"Source name: {doc.metadata['source'].split(os.path.sep)[-1]} | Source content: '{doc.page_content.replace('\n', ' ')}' - end of content"
        for doc in sources
    ]
    return "\n\n\n".join(formatted_strings)


def create_llm(llm_name):
    # Return LLM instance based on the input
    return llm_name if not isinstance(llm_name, str) else OpenAI(model_name=llm_name)


def hypothetical_document_embeddings(question, llm):
    # Generate hypothetical document embeddings
    message = f"{hypothetical_prompt} {question} :"
    output = llm(message)
    print("output: ", output)
    return output
