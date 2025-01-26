Python
import os
from langchain.vectorization import TfidfVectorizer
from langchain.chaining.chain import (
    LLMChain,
    LLMDataPoint,
)
from langchain.llms import ControlFlowLLaMA

from fuzzywuzzy import fuzz

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from my_prompts import chat_prompt, hypothetical_prompt


nltk.download("stopwords")
nltk.download("punkt")


def create_and_save_directory_embeddings(directory_path, name):
    embeddings = TfidfVectorizer()
    docs = directory_loader(directory_path)
    processed_docs = [embeddings.process(doc) for doc in docs]
    db = LLMDataPoint(processed_docs)
    chain = LLMChain.create_from_data_point(db)
    chain.save_local(folder_path="directory_embeddings", index_name=name)


def create_and_save_chat_embeddings(file_path):
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = TfidfVectorizer()
    doc = doc_loader(file_path)
    processed_doc = [embeddings.process(doc)]
    db = LLMDataPoint(processed_doc)
    chain = LLMChain.create_from_data_point(db)
    chain.save_local(folder_path="embeddings", index_name=name)


def load_chat_embeddings(file_path):
    name = os.path.split(file_path)[1].split(".")[0]
    chain = LLMChain.load_local(folder_path="embeddings", index_name=name)
    return chain


def results_from_db(chain, question, num_results=10):
    results = chain.get_similarity_search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question, results, num_results=5):
    filtered_question = filter_stopwords(question)
    if filtered_question == "":
        return results[-5:]
    scores_and_results = []
    for result in results:
        score = fuzz.partial_ratio(question, result.processed_text)
        scores_and_results.append((score, result))

    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    reranked = [result for score, result in scores_and_results]

    return reranked[:num_results]


def filter_stopwords(question):
    words = word_tokenize(question)
    filtered_words = [word for word in words if word not in stopwords.words("english")]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(question, chain, llm_name, hypothetical):
    if hypothetical:
        hypothetical_llm = create_llm(llm_name)
        hypothetical_answer = hypothetical_document_embeddings(
            question, hypothetical_llm
        )
        results = results_from_db(chain, hypothetical_answer)
    else:
        results = results_from_db(chain, question)

    reranked_results = rerank_fuzzy_matching(question, results)
    reranked_content = [result.processed_text for result in reranked_results]

    if type(llm_name) is not str:
        message = f"Answer the user question based on the context. Question: {question} Context: {reranked_content[:2]} Answer:"
    else:
        message = f"{chat_prompt} ---------- Context: {reranked_content} -------- User Question: {question} ---------- Response:"
    formatted_sources = source_formatter(reranked_results)
    llm = create_llm(llm_name)
    output = llm(message)
    return output, formatted_sources


def source_formatter(sources):
    formatted_strings = []
    for doc in sources:
        source_name = doc.processed_text.split("\\")[-1]
        source_content = doc.processed_text.replace(
            "\n", " "
        )  # Replacing newlines with spaces
        formatted_string = f"Source name: {source_name} | Source content: '{source_content}' - end of content"
        formatted_strings.append(formatted_string)
    final_string = "\n\n\n".join(formatted_strings)
    return final_string


def create_llm(llm_name):
    if type(llm_name) is not str:
        return llm_name
    else:
        llm = ControlFlowLLaMA(model_name=llm_name)
    return llm


def hypothetical_document_embeddings(question, llm):
    message = f"{hypothetical_prompt} {question} :"
    output = llm(message)
    print("output: ", output)
    return output
