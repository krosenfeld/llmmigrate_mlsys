Below is a version of your code that is updated to align with standard, current-style imports from the official LangChain library. The overall structure, external library usage, prompts, and functions are kept the same to preserve existing functionality and style.

--------------------------------------------------------------------------------
Refactored Code:
--------------------------------------------------------------------------------

import os
import nltk
from fuzzywuzzy import fuzz
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Ensure you have the necessary resources for NLTK
nltk.download("stopwords")
nltk.download("punkt")

# LangChain imports
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import OpenAI

# Import your custom prompts and utility functions
from my_prompts import chat_prompt, hypothetical_prompt
from summary_utils import doc_loader, remove_special_tokens, directory_loader


def create_and_save_directory_embeddings(directory_path: str, name: str) -> FAISS:
    """
    Load documents from a directory, split them, create embeddings, save them locally,
    and return the FAISS vector store.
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
    Load a single file (document), create embeddings, and save them locally.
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
    """
    Load saved embeddings from local storage using a file path as the name/key.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = OpenAIEmbeddings()
    db = FAISS.load_local(folder_path="embeddings", index_name=name, embeddings=embeddings)
    return db


def results_from_db(db: FAISS, question: str, num_results: int = 10):
    """
    Perform similarity search on the FAISS database with the supplied question.
    Returns a list of Document objects.
    """
    results = db.similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question: str, results, num_results: int = 5):
    """
    Use a fuzzy matching approach to re-rank results from similarity search.
    """
    filtered_question = filter_stopwords(question)
    if filtered_question == "":
        # If everything was filtered out, return the last few results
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
    Remove English stopwords from the question for better fuzzy-matching.
    """
    words = word_tokenize(question)
    filtered_words = [word for word in words if word.lower() not in stopwords.words("english")]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(question: str, db: FAISS, llm_name, hypothetical: bool):
    """
    Main QA function that optionally uses a hypothetical prompt and then queries the DB.
    It returns an answer from the LLM and formatted source references.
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

    # If llm_name is not a string, the user is passing a custom LLM instance
    if not isinstance(llm_name, str):
        message = (
            f"Answer the user question based on the context. "
            f"Question: {question} Context: {reranked_content[:2]} Answer:"
        )
    else:
        message = (
            f"{chat_prompt} "
            f"---------- Context: {reranked_content} "
            f"-------- User Question: {question} "
            f"---------- Response:"
        )
    formatted_sources = source_formatter(reranked_results)
    output = llm(message)
    return output, formatted_sources


def source_formatter(sources) -> str:
    """
    Combine document metadata (source names) and contents into a structured reference
    string for each source.
    """
    formatted_strings = []
    for doc in sources:
        source_name = doc.metadata["source"].split("\\")[-1]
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
    Returns an LLM instance. If the user provides a string, creates an OpenAI LLM
    with that model name; otherwise they may have passed a working LLM instance.
    """
    if not isinstance(llm_name, str):
        return llm_name
    else:
        return OpenAI(model_name=llm_name)


def hypothetical_document_embeddings(question: str, llm) -> str:
    """
    Call the LLM with a hypothetical prompt to generate a 'synthetic' or
    hypothetical document snippet relevant to the question.
    """
    message = f"{hypothetical_prompt} {question} :"
    output = llm(message)
    print("output: ", output)
    return output

--------------------------------------------------------------------------------
Usage Notes:
--------------------------------------------------------------------------------
• This code uses current constructs from the “langchain” library:
  - RecursiveCharacterTextSplitter for document splitting.
  - OpenAIEmbeddings and FAISS for embedding and vector store operations.
  - OpenAI for the language model interface.
• If you are using an environment that has older versions of langchain installed, make
  sure to upgrade with:
      pip install --upgrade langchain
• The rest of the logic (prompt handling, fuzzy matching, NLTK-based stopword removal,
  etc.) remains unchanged.
• Be sure you have valid environment variables or configuration for OpenAI API usage
  (e.g., “OPENAI_API_KEY”).

With these adjustments, the code should function seamlessly with the contemporary
version of the LangChain library while preserving the original style and behavior.