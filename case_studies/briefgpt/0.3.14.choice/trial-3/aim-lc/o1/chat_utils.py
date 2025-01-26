Below is a refactored version of your code that aligns with the newer layout of the LangChain ecosystem. In particular, it replaces the original “langchain” imports with those from the “langchain_community” and “langchain_text_splitters” modules as needed, and uses the new ChatOpenAI and FAISS classes. The core functionality, style, and structure are unchanged.

--------------------------------------------------------------------------------
import os

# Text splitter is now in langchain_text_splitters
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Embeddings and VectorStore classes are now in langchain_community
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# OpenAI chat model can be mapped to ChatOpenAI to preserve usage as "OpenAI"
from langchain_community.chat_models import ChatOpenAI as OpenAI

from fuzzywuzzy import fuzz
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from my_prompts import chat_prompt, hypothetical_prompt

from summary_utils import doc_loader, remove_special_tokens, directory_loader

nltk.download("stopwords")
nltk.download("punkt")


def create_and_save_directory_embeddings(directory_path, name):
    embeddings = OpenAIEmbeddings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = directory_loader(directory_path)
    split_docs = splitter.split_documents(docs)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="directory_embeddings", index_name=name)
    return db


def create_and_save_chat_embeddings(file_path):
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = OpenAIEmbeddings()
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISS.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="embeddings", index_name=name)


def load_chat_embeddings(file_path):
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = OpenAIEmbeddings()
    # If needed, you can pass allow_dangerous_deserialization=True if you trust the source file.
    db = FAISS.load_local(
        folder_path="embeddings",
        index_name=name,
        embeddings=embeddings,
        # allow_dangerous_deserialization=True  # Uncomment if appropriate for your environment
    )
    return db


def results_from_db(db: FAISS, question, num_results=10):
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question, results, num_results=5):
    filtered_question = filter_stopwords(question)
    if filtered_question == "":
        return results[-5:]
    scores_and_results = []
    for result in results:
        score = fuzz.partial_ratio(question, result.page_content)
        scores_and_results.append((score, result))

    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    reranked = [result for score, result in scores_and_results]

    return reranked[:num_results]


def filter_stopwords(question):
    words = word_tokenize(question)
    filtered_words = [word for word in words if word.lower() not in stopwords.words("english")]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(question, db, llm_name, hypothetical):
    llm = create_llm(llm_name)
    if hypothetical:
        hypothetical_llm = create_llm(llm_name)
        hypothetical_answer = hypothetical_document_embeddings(question, hypothetical_llm)
        results = results_from_db(db, hypothetical_answer)
    else:
        results = results_from_db(db, question)
    reranked_results = rerank_fuzzy_matching(question, results)
    reranked_content = [result.page_content for result in reranked_results]

    if type(llm_name) is not str:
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
    formatted_strings = []
    for doc in sources:
        source_name = doc.metadata["source"].split("\\")[-1]
        source_content = doc.page_content.replace("\n", " ")
        formatted_string = (
            f"Source name: {source_name} | Source content: '{source_content}' - end of content"
        )
        formatted_strings.append(formatted_string)
    final_string = "\n\n\n".join(formatted_strings)
    return final_string


def create_llm(llm_name):
    if type(llm_name) is not str:
        return llm_name
    else:
        llm = OpenAI(model_name=llm_name)
    return llm


def hypothetical_document_embeddings(question, llm):
    message = f"{hypothetical_prompt} {question} :"
    output = llm(message)
    print("output: ", output)
    return output

--------------------------------------------------------------------------------

Explanation of Changes:

1. Imports from langchain_community and langchain_text_splitters:  
   • OpenAIEmbeddings, FAISS, and ChatOpenAI (aliased as OpenAI) are now brought in from “langchain_community.”  
   • The RecursiveCharacterTextSplitter is now imported from langchain_text_splitters instead of langchain.  

2. Optional Deserialization Flag for FAISS.load_local:  
   • The newer version of FAISS may require setting allow_dangerous_deserialization=True if you trust the local index pickle. You can uncomment it if appropriate.  

3. Overall Structure Unchanged:  
   • All original methods and logic remain the same. The code differs purely in import statements and slight usage clarifications, so that it will continue to function with the updated library.