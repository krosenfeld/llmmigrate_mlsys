Python
import os
from typing import List

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import ControlFlowLLM, LLaMA

from fuzzywuzzy import fuzz
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from my_prompts import chat_prompt, hypothetical_prompt


nltk.download("stopwords")
nltk.download("punkt")


class DocumentStore:
    def __init__(self):
        self.embeddings = OpenAIEmbeddings()
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

    def load(self, file_path: str) -> FAISS:
        name = os.path.split(file_path)[1].split(".")[0]
        db = FAISS.load_local(folder_path="directory_embeddings", index_name=name, embeddings=self.embeddings)
        return db

    def create_and_save_directory_embeddings(self, directory_path: str, name: str):
        docs = directory_loader(directory_path)
        split_docs = self.splitter.split_documents(docs)
        processed_split_docs = remove_special_tokens(split_docs)
        db = FAISS.from_documents(processed_split_docs, self.embeddings)
        db.save_local(folder_path="directory_embeddings", index_name=name)

    def create_and_save_chat_embeddings(self, file_path: str):
        name = os.path.split(file_path)[1].split(".")[0]
        doc = doc_loader(file_path)
        split_docs = self.splitter.split_documents(doc)
        processed_split_docs = remove_special_tokens(split_docs)
        db = FAISS.from_documents(processed_split_docs, self.embeddings)
        db.save_local(folder_path="embeddings", index_name=name)


def results_from_db(db: FAISS, question: str, num_results: int = 10) -> List[FAISS]:
    return db.similarity_search(question, k=num_results)


def rerank_fuzzy_matching(question: str, results: List[FAISS], num_results: int = 5):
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


def filter_stopwords(question: str) -> str:
    words = word_tokenize(question)
    filtered_words = [word for word in words if word not in stopwords.words("english")]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


def qa_from_db(question: str, db: FAISS, llm_name: str, hypothetical: bool) -> (str, str):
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
        message = f"Answer the user question based on the context. Question: {question} Context: {reranked_content[:2]} Answer:"
    else:
        message = f"{chat_prompt} ---------- Context: {reranked_content} -------- User Question: {question} ---------- Response:"
    formatted_sources = source_formatter(reranked_results)
    output, _ = llm.process_text(input=message, max_length=1024, top_k=5, stop=False)
    return output, formatted_sources


def source_formatter(sources):
    formatted_strings = []
    for doc in sources:
        source_name = doc.metadata["source"].split("\\")[-1]
        source_content = doc.page_content.replace("\n", " ")  # Replacing newlines with spaces
        formatted_string = f"Source name: {source_name} | Source content: '{source_content}' - end of content"
        formatted_strings.append(formatted_string)
    final_string = "\n\n\n".join(formatted_strings)
    return final_string


def create_llm(llm_name):
    if type(llm_name) is not str:
        return llm_name
    else:
        return LLaMA(temperature=0.7, use_auth_token=True)


def hypothetical_document_embeddings(question: str, llm):
    message = f"{hypothetical_prompt} {question}:"
    output = llm(message)
    print("output: ", output)
    return output

