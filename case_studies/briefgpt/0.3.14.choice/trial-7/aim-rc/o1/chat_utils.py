Below is a refactored version of your code that uses the official langchain library in a style and structure similar to your original, while maintaining the same functionality.

--------------------------------------------------------------------------------
Refactored Code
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

# Download NLTK resources as needed
nltk.download("stopwords")
nltk.download("punkt")


def create_and_save_directory_embeddings(directory_path, name):
    """
    Create embeddings for all documents in the specified directory and save them.

    Args:
        directory_path (str): Path to the directory containing documents.
        name (str): A name to use when saving the FAISS index.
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
    Create embeddings for a single file's content and save them.

    Args:
        file_path (str): Path to the file to load and embed.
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
    Load a FAISS database from disk for the given file.

    Args:
        file_path (str): Path to the file whose associated FAISS index is to be loaded.

    Returns:
        FAISS: An instance of the loaded FAISS vector store.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = OpenAIEmbeddings()
    db = FAISS.load_local(folder_path="embeddings", index_name=name, embeddings=embeddings)
    return db


def results_from_db(db: FAISS, question, num_results=10):
    """
    Retrieve similarity search results from the FAISS database.

    Args:
        db (FAISS): The vector store instance.
        question (str): A user query.
        num_results (int): Number of results to return. Defaults to 10.

    Returns:
        list: A list of Document objects most relevant to the question.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question, results, num_results=5):
    """
    Rerank results using fuzzy matching on their text content.

    Args:
        question (str): The user query.
        results (list): List of Document objects.
        num_results (int): Number of results to keep after reranking.

    Returns:
        list: A reranked subset of Document objects.
    """
    filtered_question = filter_stopwords(question)
    if not filtered_question.strip():
        return results[-5:] if len(results) >= 5 else results

    scores_and_results = []
    for result in results:
        score = fuzz.partial_ratio(question, result.page_content)
        scores_and_results.append((score, result))

    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    reranked = [res for _, res in scores_and_results]
    return reranked[:num_results]


def filter_stopwords(question):
    """
    Remove stopwords from the question for better fuzzy matching.

    Args:
        question (str): A user query.

    Returns:
        str: The question with stopwords removed.
    """
    words = word_tokenize(question)
    filtered_words = [word for word in words if word.lower() not in stopwords.words("english")]
    return " ".join(filtered_words)


def qa_from_db(question, db, llm_name, hypothetical):
    """
    Retrieve Q&A results from the FAISS db and pass relevant context to the LLM.

    Args:
        question (str): A user query.
        db (FAISS): The vector store instance.
        llm_name (Union[str, Any]): The LLM name or a pre-initialized LLM object.
        hypothetical (bool): Whether or not to generate hypothetical context first.

    Returns:
        tuple: (The LLM's response, a formatted string of source segments)
    """
    llm = create_llm(llm_name)
    if hypothetical:
        hypothetical_llm = create_llm(llm_name)
        hypothetical_answer = hypothetical_document_embeddings(question, hypothetical_llm)
        results = results_from_db(db, hypothetical_answer)
    else:
        results = results_from_db(db, question)

    reranked_results = rerank_fuzzy_matching(question, results)
    reranked_content = [doc.page_content for doc in reranked_results]

    # If llm_name is not a string, we're probably being passed a custom LLM instance
    if not isinstance(llm_name, str):
        message = (
            f"Answer the user question based on the context.\n"
            f"Question: {question}\nContext: {reranked_content[:2]}\nAnswer:"
        )
    else:
        message = (
            f"{chat_prompt}\n"
            f"----------\nContext: {reranked_content}\n"
            f"----------\nUser Question: {question}\n"
            f"----------\nResponse:"
        )

    formatted_sources = source_formatter(reranked_results)
    output = llm(message)
    return output, formatted_sources


def source_formatter(sources):
    """
    Format source information for display.

    Args:
        sources (list): List of Document objects to format.

    Returns:
        str: A newline-separated string describing the source segments.
    """
    formatted_strings = []
    for doc in sources:
        # Handle cases where 'source' may not be present
        source_name = doc.metadata.get("source", "unknown").split("\\")[-1]
        source_content = doc.page_content.replace("\n", " ")
        formatted_string = (
            f"Source name: {source_name} | "
            f"Source content: '{source_content}' - end of content"
        )
        formatted_strings.append(formatted_string)
    return "\n\n\n".join(formatted_strings)


def create_llm(llm_name):
    """
    Create or pass through an LLM instance.

    Args:
        llm_name (Union[str, Any]): The LLM name as a string or an initialized LLM object.

    Returns:
        Any: A usable LLM instance.
    """
    if isinstance(llm_name, str):
        return OpenAI(model_name=llm_name)
    return llm_name


def hypothetical_document_embeddings(question, llm):
    """
    Generate hypothetical context for the question using a prompt.

    Args:
        question (str): The user query.
        llm (Any): A language model instance.

    Returns:
        str: Hypothetical context generated by the LLM.
    """
    prompt_input = f"{hypothetical_prompt} {question} :"
    output = llm(prompt_input)
    print("Hypothetical context output:", output)
    return output

--------------------------------------------------------------------------------
Notes on Compatibility
--------------------------------------------------------------------------------
1. All references to langchain library components (RecursiveCharacterTextSplitter, 
   OpenAIEmbeddings, FAISS, and OpenAI) are compatible with the current 
   langchain Python package.  
2. The method signatures for FAISS's save_local and load_local remain consistent 
   and should work as shown.  
3. The usage of split_documents from RecursiveCharacterTextSplitter matches 
   langchain’s current API, which returns a list of Document objects.  

This refactored code should run under the official langchain library while 
maintaining the same structure, style, and functionality you originally had.