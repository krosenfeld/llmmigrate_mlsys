
import os
import re
from io import StringIO
from typing import Any, List, Optional, Tuple, Union
import uuid

import PyPDF2
import streamlit as st
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import VectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import FAISS

from chat_utils import (
    create_and_save_chat_embeddings,
    doc_loader,
    load_chat_embeddings,
    qa_from_db,
)
from my_prompts import file_combine, file_map, youtube_combine, youtube_map
from summary_utils import (
    doc_to_final_summary,
    doc_to_text,
    summary_prompt_creator,
    token_counter,
)


def pdf_to_text(pdf_file: Any) -> bytes:
    """
    Convert a PDF file to a string of text.

    :param pdf_file: The PDF file to convert.

    :return: A string of text.
    """
    pdf_reader = PyPDF2.PdfReader(pdf_file)
    text = StringIO()
    for i in range(len(pdf_reader.pages)):
        p = pdf_reader.pages[i]
        text.write(p.extract_text())
    return text.getvalue().encode("utf-8")


def check_gpt_4() -> bool:
    """
+    Check if the user has access to GPT-4o.
+
+    :return: True if the user has access to GPT-4o, False otherwise.
+    """
+    try:
+        ChatOpenAI(model_name="gpt-4o").invoke("Hi")
+        return True
+    except Exception:
+        return False


def token_limit(doc: Document, maximum: int = 200000) -> bool:
    """
     Check if a document has more tokens than a specified maximum.
 
     :param doc: The langchain Document object to check.
@@ -29,7 +29,7 @@
     return True
 
 
-def token_minimum(doc, minimum=2000):
+def token_minimum(doc: Document, minimum: int = 2000) -> bool:
     """
     Check if a document has more tokens than a specified minimum.
 
@@ -44,9 +44,10 @@
     return True
 
 
-def validate_api_key(model_name="gpt-4o-mini"):
+def validate_api_key(model_name: str = "gpt-4o-mini") -> bool:
+    """Validates the API key."""
     try:
-        ChatOpenAI(model_name=model_name).call_as_llm("Hi")
+        ChatOpenAI(model_name=model_name).invoke("Hi")
         print("API Key is valid")
         return True
     except Exception as e:
@@ -55,14 +56,14 @@
         print("Invalid API key.")
 
 
-def create_chat_model_for_summary(use_gpt_4):
+def create_chat_model_for_summary(use_gpt_4: bool) -> BaseChatModel:
     """
     Create a chat model ensuring that the token limit of the overall summary is not exceeded - GPT-4 has a higher token limit.
 
-    :param api_key: The OpenAI API key to use for the chat model.
-
     :param use_gpt_4: Whether to use GPT-4 or not.
 
     :return: A chat model.
     """
     if use_gpt_4:
         return ChatOpenAI(temperature=0, max_tokens=500, model_name="gpt-4o")
     else:
@@ -70,7 +71,12 @@
 
 
 def process_summarize_button(
-    file_or_transcript, use_gpt_4, find_clusters, file=True
+    file_or_transcript: Union[str, Document],
+    use_gpt_4: bool,
+    find_clusters: bool,
+    file: bool = True,
+) -> None:
+
     """
     Processes the summarize button, and displays the summary if input and doc size are valid
 
@@ -83,7 +89,7 @@
 
     :return: None
     """
-    if not validate_input(file_or_transcript, use_gpt_4):
+    if not validate_input(file_or_transcript, use_gpt_4):  # type: ignore
         return
 
     with st.spinner("Summarizing... please wait..."):
@@ -128,7 +134,7 @@
         st.text(f" Summary saved to summaries/{name}_summary.txt")
 
 
-def validate_doc_size(doc):
+def validate_doc_size(doc: Document) -> bool:
     """
     Validates the size of the document
 
@@ -146,7 +152,9 @@
     return True
 
 
-def validate_input(file_or_transcript, use_gpt_4):
+def validate_input(
+    file_or_transcript: Optional[Union[str, Document]], use_gpt_4: bool
+) -> bool:
     """
     Validates the user input, and displays warnings if the input is invalid
 
@@ -157,7 +165,7 @@
     :return: True if the input is valid, False otherwise
     """
     if file_or_transcript is None:
-        st.warning("Please upload a file or enter a YouTube URL.")
+        st.warning("Please upload a file or enter a YouTube URL or transcript.")
         return False
 
     if not validate_api_key():
@@ -171,12 +179,15 @@
     return True
 
 
-def generate_answer(db=None, llm_model=None, hypothetical=False):
+def generate_answer(
+    db: Optional[VectorStore] = None,
+    llm_model: Optional[BaseChatModel] = None,
+    hypothetical: bool = False,
+) -> Optional[Tuple[str, List[Any]]]:
     user_message = st.session_state.text_input
     if db and user_message.strip() != "":
         with st.spinner("Generating answer..."):
-            print("About to call API")
             sys_message, sources = qa_from_db(user_message, db, llm_model, hypothetical)
-            print("Done calling API")
             st.session_state.history.append({"message": user_message, "is_user": True})
             st.session_state.history.append({"message": sys_message, "is_user": False})
             st.session_state.sources = []
@@ -187,7 +198,7 @@
         print(db)
 
 
-def load_db_from_file_and_create_if_not_exists(file_path):
+def load_db_from_file_and_create_if_not_exists(file_path: str) -> Optional[VectorStore]:
     with st.spinner("Loading chat embeddings..."):
         try:
             db = load_chat_embeddings(file_path)
@@ -204,10 +215,12 @@
     return db
 
 
-def load_dir_chat_embeddings(file_path):
+def load_dir_chat_embeddings(file_path: str) -> Optional[VectorStore]:
+    """Loads chat embeddings from a directory."""
     name = os.path.split(file_path)[1].split(".")[0]
     embeddings = OpenAIEmbeddings()
     try:
+
         db = FAISS.load_local(
             folder_path="directory_embeddings", index_name=name, embeddings=embeddings
         )
@@ -217,3 +230,4 @@
 
     return db
 
+
