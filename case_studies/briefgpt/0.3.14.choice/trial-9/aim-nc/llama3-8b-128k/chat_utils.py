
import os
from langchain.chains.base import Chain
from langchain.llms.openai import OpenAIArchitectureLLM
from langchain.vectorstores.faiss import FAISSVectorStore
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from my_prompts import chat_prompt, hypothetical_prompt


nltk.download("stopwords")
nltk.download("punkt")


class MyChain(Chain):
    def __init__(self):
        super().__init__(llm=OpenAIArchitectureLLM(model_name="text-davinci-003"))

    async def handle(self, input_string):
        # Original code for creating and saving directory embeddings
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        docs = directory_loader(input_string)
        split_docs = splitter.split_documents(docs)
        processed_split_docs = remove_special_tokens(split_docs)
        db = FAISSVectorStore.from_documents(processed_split_docs)
        return db

    async def process(self, input_string):
        # Original code for loading chat embeddings
        name = os.path.split(input_string)[1].split(".")[0]
        db = FAISSVectorStore.load_local(index_name=name)
        return db

    async def search(self, query, num_results=10):
        # Original code for similarity search
        results = self.db.similarity_search(query, k=num_results)
        return results

    async def rerank(self, question, results, num_results=5):
        # Original code for reranking fuzzy matching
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

    async def filter_stopwords(self, question):
        # Original code for filtering stopwords
        words = word_tokenize(question)
        filtered_words = [word for word in words if word not in stopwords.words("english")]
        filtered_sentence = " ".join(filtered_words)
        return filtered_sentence

    async def qa_from_db(self, question, db, hypothetical):
        # Original code for QA from DB
        llm = self.llm
        if hypothetical:
            hypothetical_llm = create_llm(llm_name="text-davinci-003")
            hypothetical_answer = hypothetical_document_embeddings(
                question, hypothetical_llm
            )
            results = await self.search(hypothetical_answer)
        else:
            results = await self.search(question)

        reranked_results = await self.rerank(question, results)
        reranked_content = [result.page_content for result in reranked_results]

        if type(self.llm.model_name) is not str:
            message = f"Answer the user question based on the context. Question: {question} Context: {reranked_content[:2]} Answer:"
        else:
            message = f"{chat_prompt} ---------- Context: {reranked_content} -------- User Question: {question} ---------- Response:"
        formatted_sources = source_formatter(reranked_results)
        output = await llm(message)
        return output, formatted_sources


def source_formatter(sources):
    # Original code for formatting sources
    formatted_strings = []
    for doc in sources:
        source_name = doc.metadata["source"].split("\\")[-1]
        source_content = doc.page_content.replace(
            "\n", " "
        )  # Replacing newlines with spaces
        formatted_string = f"Source name: {source_name} | Source content: '{source_content}' - end of content"
        formatted_strings.append(formatted_string)
    final_string = "\n\n\n".join(formatted_strings)
    return final_string


def create_llm(llm_name):
    # Original code for creating LLM
    if type(llm_name) is not str:
        return llm_name
    else:
        llm = OpenAIArchitectureLLM(model_name=llm_name)
    return llm

def hypothetical_document_embeddings(question, llm):
    # Original code for hypothetical document embeddings
    message = f"{hypothetical_prompt} {question} :"
    output = await llm(message)
    print("output: ", output)
    return output


# Example usage:
my_chain = MyChain()
db = await my_chain.handle("directory_path")
results = await db.search("query", num_results=10)
reranked_results = await my_chain.rerank("question", results, num_results=5)
output, formatted_sources = await my_chain.qa_from_db("question", db, hypothetical=False)
