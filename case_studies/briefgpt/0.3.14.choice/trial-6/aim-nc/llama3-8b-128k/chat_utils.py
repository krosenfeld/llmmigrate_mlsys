Python
import os
from langchain.chains.base import LanguageModelChain
from langchain.prompts import PromptTemplate
from langchain.vectorstores.faiss import FAISSVectorStore
from langchain.embeddings.openai import OpenAIEmbedding

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from my_prompts import chat_prompt, hypothetical_prompt


nltk.download("stopwords")
nltk.download("punkt")


def create_and_save_directory_embeddings(directory_path, name):
    embeddings = OpenAIEmbing()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = directory_loader(directory_path)
    split_docs = splitter.split_documents(docs)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISSVectorStore.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="directory_embeddings", index_name=name)
    return db


def create_and_save_chat_embeddings(file_path):
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = OpenAIEmbing()
    doc = doc_loader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(doc)
    processed_split_docs = remove_special_tokens(split_docs)
    db = FAISSVectorStore.from_documents(processed_split_docs, embeddings)
    db.save_local(folder_path="embeddings", index_name=name)


def load_chat_embeddings(file_path):
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = OpenAIEmbing()
    db = FAISSVectorStore.load_local(
        folder_path="embeddings", index_name=name, embeddings=embeddings
    )
    return db


def results_from_db(db: FAISSVectorStore, question, num_results=10):
    results = db.search(question, k=num_results)
    return results


def rerank_fuzzy_matching(question, results, num_results=5):
    filtered_question = filter_stopwords(question)
    if filtered_question == "":
        return results[-5:]
    scores_and_results = []
    for result in results:
        score = fuzz.partial_ratio(question, result[0])
        scores_and_results.append((score, result))

    scores_and_results.sort(key=lambda x: x[0], reverse=True)
    reranked = [result for score, result in scores_and_results]

    return reranked[:num_results]


def filter_stopwords(question):
    words = word_tokenize(question)
    filtered_words = [word for word in words if word not in stopwords.words("english")]
    filtered_sentence = " ".join(filtered_words)
    return filtered_sentence


class QAChain(LanguageModelChain):
    def __init__(self, llm_name):
        super().__init__()
        self.llm_name = llm_name
        self.prompt_template = PromptTemplate(
            input_key="user_input", output_key="response"
        )
        self.add_node("user_input")
        self.add_node("response")

    async def generate(self, user_input):
        if hypothetical:
            hypothetical_llm = create_llm(llm_name)
            hypothetical_answer = hypothetical_document_embeddings(user_input, hypothetical_llm)
            results = await self.get_results(hypothetical_answer)
        else:
            results = await self.get_results(user_input)

        reranked_results = await self.rerank_fuzzy_matching(user_input, results)
        formatted_sources = await self.format_sources(reranked_results)

        message = f"{chat_prompt} ---------- Context: {reranked_results[:2]} Answer:"
        output = await self.llm(message)
        return output, formatted_sources

    async def get_results(self, user_input):
        db = load_chat_embeddings(file_path)
        results = await self.db.search(user_input, k=num_results)
        return results

    async def rerank_fuzzy_matching(self, question, results, num_results=5):
        # Same logic as before
        pass

    async def format_sources(self, sources):
        # Same logic as before
        pass


def qa_from_db(question, db, llm_name, hypothetical):
    chain = QAChain(llm_name)
    if hypothetical:
        hypothetical_answer = hypothetical_document_embeddings(question, hypothetical_llm)
        results = await chain.get_results(hypothetical_answer)
    else:
        results = await chain.get_results(question)

    reranked_results = await chain.rerank_fuzzy_matching(question, results)
    formatted_sources = await chain.format_sources(reranked_results)

    message = f"{chat_prompt} ---------- Context: {reranked_results[:2]} Answer:"
    output = await chain.llm(message)
    return output, formatted_sources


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
