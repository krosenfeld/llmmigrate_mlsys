Below is a refactored version that imports and uses objects from the current, official langchain library. The overall functionality, style, and structure are preserved:

--------------------------------------------------------------------------------
import os

import nltk
from fuzzywuzzy import fuzz
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# LangChain imports (using the official library)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import OpenAI

# Custom modules (preserve your local references and usage)
from my_prompts import chat_prompt, hypothetical_prompt
from summary_utils import doc_loader, remove_special_tokens, directory_loader

nltk.download("stopwords")
nltk.download("punkt")


def create_and_save_directory_embeddings(directory_path: str, name: str) -> FAISS:
    """
    Load all documents from a directory, split them into chunks, embed them with
    OpenAI embeddings, store them in a FAISS index, and save that index locally.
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
    """
    Load a single document from a file, split it into chunks, embed it with
    OpenAI embeddings, store in FAISS, and save locally.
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
    """
    Load a previously-saved FAISS index for a file.
    """
    name = os.path.splitext(os.path.basename(file_path))[0]
    embeddings = OpenAIEmbeddings()
    db = FAISS.load_local(folder_path="embeddings", index_name=name, embeddings=embeddings)
    return db


def results_from_db(db: FAISS, question: str, num_results: int = 10):
    """
    Retrieve top-matching docs from a FAISS vector store.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question: str, results, num_results: int = 5):
    """
    Rerank query results with fuzzy matching on the question to further refine
    relevant results.
    """
    filtered_question = filter_stopwords(question)
    if not filtered_question.strip():
        return results[-5:]

    scores_and_results = []
    for result in results:
        score = fuzz.partial_ratio(question, result.page_content)
        scores_and_results.append((score, result))

    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    reranked = [result for _, result in scores_and_results]
    return reranked[:num_results]


def filter_stopwords(question: str) -> str:
    """
    Filter out stopwords to refine the question for fuzzy matching.
    """
    words = word_tokenize(question)
    filtered_words = [word for word in words if word.lower() not in stopwords.words("english")]
    return " ".join(filtered_words)


def qa_from_db(question: str, db: FAISS, llm_name, hypothetical: bool):
    """
    1. Optionally create a hypothetical context based on the user's question.  
    2. Search the vector store for matching documents.  
    3. Rerank them with fuzzy matching.  
    4. Format them into a single context for the LLM to generate an answer.
    """
    llm = create_llm(llm_name)
    if hypothetical:
        # Optionally generate hypothetical answer to use as query
        hypothetical_llm = create_llm(llm_name)
        hypothetical_answer = hypothetical_document_embeddings(question, hypothetical_llm)
        results = results_from_db(db, hypothetical_answer)
    else:
        results = results_from_db(db, question)

    reranked_results = rerank_fuzzy_matching(question, results)
    reranked_content = [res.page_content for res in reranked_results]

    # Create a message for the LLM
    if isinstance(llm_name, str):
        message = (
            f"{chat_prompt} "
            f"---------- Context: {reranked_content} "
            f"-------- User Question: {question} "
            f"---------- Response:"
        )
    else:
        # If an LLM object is passed directly
        message = (
            f"Answer the user question based on the context."
            f" Question: {question} Context: {reranked_content[:2]} Answer:"
        )

    formatted_sources = source_formatter(reranked_results)
    output = llm(message)
    return output, formatted_sources


def source_formatter(sources) -> str:
    """
    Format source documents for readability.
    """
    formatted_strings = []
    for doc in sources:
        source_name = os.path.basename(doc.metadata.get("source", ""))
        source_content = doc.page_content.replace("\n", " ")
        formatted_strings.append(
            f"Source name: {source_name} | Source content: '{source_content}' - end of content"
        )
    return "\n\n\n".join(formatted_strings)


def create_llm(llm_name):
    """
    If an LLM name (str) is given, create an OpenAI model with that name.
    Otherwise, assume llm_name is already an LLM object.
    """
    if isinstance(llm_name, str):
        return OpenAI(model_name=llm_name)
    return llm_name


def hypothetical_document_embeddings(question: str, llm) -> str:
    """
    Prompt the LLM to produce hypothetical context or expansions for the user question.
    """
    message = f"{hypothetical_prompt} {question} :"
    output = llm(message)
    print("output: ", output)
    return output

--------------------------------------------------------------------------------

This version uses imports from the standard langchain (e.g., “from langchain.text_splitter import RecursiveCharacterTextSplitter”, “from langchain.vectorstores import FAISS”, etc.), while preserving the same logical flow, functionality, and structure as your original code.