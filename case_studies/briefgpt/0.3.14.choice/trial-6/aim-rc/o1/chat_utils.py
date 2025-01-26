Below is a version of your code that uses the standard “langchain” library imports and maintains functionality, style, and structure:

--------------------------------------------------------------------------------
Refactored code:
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
    Create FAISS embeddings from all documents in a directory, then save them.
    
    Args:
        directory_path (str): The path where document files are located.
        name (str): A name or label for the stored embeddings.
    
    Returns:
        FAISS: A FAISS vector store database of embedded documents.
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
    Create FAISS embeddings from a single file’s document, then save them.

    Args:
        file_path (str): The file path for the document.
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
    Load previously saved FAISS embeddings from disk.

    Args:
        file_path (str): The file path that defines which index_name to load.

    Returns:
        FAISS: A loaded FAISS vector store of embedded documents.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = OpenAIEmbeddings()
    db = FAISS.load_local(
        folder_path="embeddings", index_name=name, embeddings=embeddings
    )
    return db


def results_from_db(db: FAISS, question, num_results=10):
    """
    Query the FAISS database to retrieve similar documents.

    Args:
        db (FAISS): The FAISS vector store.
        question (str): The query text.
        num_results (int, optional): Number of results to retrieve.

    Returns:
        List[Document]: A list of the most similar documents.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question, results, num_results=5):
    """
    Rerank retrieved results using fuzzy string matching on the user’s question.

    Args:
        question (str): The query text.
        results (List[Document]): Previously retrieved documents.
        num_results (int, optional): How many items to return after reranking.

    Returns:
        List[Document]: Reranked subset of documents.
    """
    filtered_question = filter_stopwords(question)
    if filtered_question == "":
        return results[-5:] if len(results) >= 5 else results

    scores_and_results = []
    for result in results:
        score = fuzz.partial_ratio(question, result.page_content)
        scores_and_results.append((score, result))

    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    reranked = [result for score, result in scores_and_results]
    return reranked[:num_results]


def filter_stopwords(question):
    """
    Remove stopwords from the query for a more targeted fuzzy matching.

    Args:
        question (str): The user’s query text.

    Returns:
        str: The filtered question.
    """
    words = word_tokenize(question)
    filtered_words = [word for word in words if word.lower() not in stopwords.words("english")]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(question, db, llm_name, hypothetical):
    """
    QA pipeline to optionally rewrite query via hypothetical prompt, retrieve from DB, 
    rerank results, and get final answer from LLM.

    Args:
        question (str): The user’s query.
        db (FAISS): The FAISS vector store.
        llm_name (Union[str, BaseLLM]): Model name or an LLM instance.
        hypothetical (bool): Whether to use hypothetical prompting.

    Returns:
        Tuple[str, str]: The final answer and formatted source metadata.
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

    if type(llm_name) is not str:
        # The user provided a custom LLM instance
        message = (
            f"Answer the user question based on the context. "
            f"Question: {question} Context: {reranked_content[:2]} Answer:"
        )
    else:
        # The user provided a string indicating which OpenAI model to use
        message = (
            f"{chat_prompt} ---------- Context: {reranked_content} "
            f"-------- User Question: {question} ---------- Response:"
        )

    formatted_sources = source_formatter(reranked_results)
    output = llm(message)
    return output, formatted_sources


def source_formatter(sources):
    """
    Format a set of source documents for easier reading.

    Args:
        sources (List[Document]): The documents to format.

    Returns:
        str: Formatted string of source metadata and contents.
    """
    formatted_strings = []
    for doc in sources:
        source_name = doc.metadata["source"].split("\\")[-1]  # Windows path handling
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
    Convenience function to create or use a provided LLM.

    Args:
        llm_name (Union[str, BaseLLM]): An OpenAI model name or LLM instance.

    Returns:
        BaseLLM: An instance of an LLM (LangChain’s OpenAI or a user-provided LLM).
    """
    if type(llm_name) is not str:
        return llm_name
    else:
        llm = OpenAI(model_name=llm_name)
        return llm


def hypothetical_document_embeddings(question, llm):
    """
    Prompt an LLM to produce a hypothetical answer (to refine or rephrase the question).

    Args:
        question (str): The user question.
        llm (BaseLLM): The language model to generate hypothetical text.

    Returns:
        str: The hypothetical or rephrased question/statement.
    """
    message = f"{hypothetical_prompt} {question} :"
    output = llm(message)
    print("output: ", output)
    return output

--------------------------------------------------------------------------------

Explanation of main changes:
• Imports reference the standard “langchain” library modules: RecursiveCharacterTextSplitter, OpenAIEmbeddings, FAISS, and OpenAI.  
• Code structure, function signatures, docstrings, fuzzy matching, and prompt usage remain the same.  
• The logic for creation/loading of embeddings and the retrieval + rerank pipeline is unchanged.  

This refactoring should ensure compatibility with the current langchain library while preserving your existing functionality.