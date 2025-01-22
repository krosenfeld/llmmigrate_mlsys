
 import PyPDF2
 import os
 from io import StringIO
 from pathlib import Path
 from typing import Any, List, Optional, Tuple, Union

 import streamlit as st
 from langchain_core.documents import Document
 from langchain_core.embeddings import Embeddings
 from langchain_core.language_models import BaseChatModel
 from langchain_core.vectorstores import VectorStore
 from langchain_community.chat_models import ChatOpenAI
 from langchain_community.embeddings import OpenAIEmbeddings
 from langchain_community.vectorstores import FAISS
 from langchain_text_splitters import RecursiveCharacterTextSplitter

 from my_prompts import file_map, file_combine, youtube_map, youtube_combine
 from summary_utils import (
    doc_to_text,
    doc_to_final_summary,
    summary_prompt_creator,
    token_counter,
 )


 def pdf_to_text(pdf_file: Path) -> bytes:
    """
    Convert a PDF file to a string of text.

    Args:
        pdf_file: The path to the PDF file to convert.

    Returns:
        A string of text.
    """
    pdf_reader = PyPDF2.PdfReader(pdf_file)
    text = StringIO()
    for i in range(len(pdf_reader.pages)):
        p = pdf_reader.pages[i]
        text.write(p.extract_text())
    return text.getvalue().encode("utf-8")


 def check_gpt_4() -> bool:
    """
    Check if the user has access to GPT-4o.

    Returns:
        True if the user has access to GPT-4o, False otherwise.
    """
    try:
        ChatOpenAI(model_name="gpt-4o").invoke("Hi")
        return True
    except Exception:
        return False


 def token_limit(doc: Document, maximum: int = 200000) -> bool:
    """
    Check if a document has more tokens than a specified maximum.

    Args:
        doc: The langchain Document object to check.
        maximum: The maximum number of tokens allowed.

    Returns:
        True if the document has less than the maximum number of tokens, False otherwise.
    """
    text = doc_to_text(doc)
    count = token_counter(text)
    print(count)
    return count <= maximum


 def token_minimum(doc: Document, minimum: int = 2000) -> bool:
    """
    Check if a document has more tokens than a specified minimum.

    Args:
        doc: The langchain Document object to check.
        minimum: The minimum number of tokens allowed.

    Returns:
         True if the document has more than the minimum number of tokens, False otherwise.
    """
    text = doc_to_text(doc)
    count = token_counter(text)
    return count >= minimum


 def validate_api_key(model_name: str = "gpt-4o-mini") -> bool:
    """
    Validates the API key by making a simple call to the OpenAI API.

    Args:
        model_name: The name of the model to use for validation.

    Returns:
        True if the API key is valid, False otherwise.
    """
    try:
        ChatOpenAI(model_name=model_name).invoke("Hi")
        print("API Key is valid")
        return True
    except Exception as e:
        print(e)
        st.warning("API key is invalid or OpenAI is having issues.")
        print("Invalid API key.")
        return False


 def create_chat_model_for_summary(use_gpt_4: bool) -> BaseChatModel:
    """
    Create a chat model ensuring that the token limit of the overall summary is not exceeded.
    GPT-4 has a higher token limit.

    Args:
        use_gpt_4: Whether to use GPT-4 or not.

    Returns:
        A chat model.
    """
    if use_gpt_4:
        return ChatOpenAI(temperature=0, max_tokens=500, model_name="gpt-4o")
    else:
        return ChatOpenAI(temperature=0, max_tokens=250, model_name="gpt-4o-mini")


 def process_summarize_button(
    file_or_transcript: Union[Path, str, List[Document]],
    use_gpt_4: bool,
    find_clusters: bool,
    file: bool = True,
 ) -> None:
    """
    Processes the summarize button, and displays the summary if input and doc size are valid.

    Args:
        file_or_transcript: The file path or transcript from the YouTube URL.
        use_gpt_4: Whether to use GPT-4 or not.
        find_clusters: Whether to find optimal clusters or not, experimental.
        file: Boolean to determine if the input is a file or not.

    Returns:
        None
    """
    if not validate_input(file_or_transcript, use_gpt_4):
        return

    with st.spinner("Summarizing... please wait..."):
        if file:
            doc = doc_loader(file_or_transcript)
            map_prompt = file_map
            combine_prompt = file_combine
            head, tail = os.path.split(file_or_transcript)
            name = tail.split(".")[0]
        else:
            doc = file_or_transcript
            map_prompt = youtube_map
            combine_prompt = youtube_combine
            name = str(file_or_transcript)[30:44].strip()

        llm = create_chat_model_for_summary(use_gpt_4)
        initial_prompt_list = summary_prompt_creator(map_prompt, "text", llm)
        final_prompt_list = summary_prompt_creator(combine_prompt, "text", llm)

        if not validate_doc_size(doc):
            return

        if find_clusters:
            summary = doc_to_final_summary(
                doc,
                10,
                initial_prompt_list,
                final_prompt_list,
                use_gpt_4,
                find_clusters,
            )
        else:
            summary = doc_to_final_summary(
                doc, 10, initial_prompt_list, final_prompt_list, use_gpt_4
            )

        st.markdown(summary, unsafe_allow_html=True)
        with open(f"summaries/{name}_summary.txt", "w") as f:
            f.write(summary)
        st.text(f" Summary saved to summaries/{name}_summary.txt")


 def validate_doc_size(doc: Document) -> bool:
    """
    Validates the size of the document.

    Args:
        doc: The document to validate.

    Returns:
        True if the doc is valid, False otherwise.
    """
    if not token_limit(doc, 800000):
        st.warning("File or transcript too big!")
        return False

    if not token_minimum(doc, 2000):
        st.warning("File or transcript too small!")
        return False
    return True


 def validate_input(
    file_or_transcript: Optional[Union[Path, str, List[Document]]], use_gpt_4: bool
 ) -> bool:
    """
    Validates the user input and displays warnings if the input is invalid.

    Args:
        file_or_transcript: The file path or transcript from the YouTube URL.
        use_gpt_4: Whether the user wants to use GPT-4.

    Returns:
         True if the input is valid, False otherwise.
    """
    if file_or_transcript is None:
        st.warning("Please upload a file or enter a YouTube URL.")
        return False

    if not validate_api_key():
        st.warning("Key not valid or API is down.")
        return False

    if use_gpt_4 and not check_gpt_4():
        st.warning("Key not valid for GPT-4.")
        return False

    return True


 def generate_answer(
    db: Optional[VectorStore] = None,
    llm_model: Optional[BaseChatModel] = None,
    hypothetical: bool = False,
 ) -> Optional[Tuple[str, str]]:
    """
    Generates an answer based on the user's message and the provided database.

    Args:
        db: The vector store to use for retrieval.
        llm_model: The chat model to use for generating the answer.
        hypothetical: Whether to use hypothetical document embeddings.

    Returns:
        A tuple containing the system message and source documents, or None if input is invalid.
    """
    user_message = st.session_state.text_input
    if db and user_message.strip() != "":
        with st.spinner("Generating answer..."):
            print("About to call API")
            sys_message, sources = qa_from_db(user_message, db, llm_model, hypothetical)
            print("Done calling API")
            st.session_state.history.append({"message": user_message, "is_user": True})
            st.session_state.history.append({"message": sys_message, "is_user": False})
            st.session_state.sources = []
            st.session_state.sources.append(sources)
            return sys_message, sources
    else:
        print(user_message)
        print("failed")
        print(db)
        return None


 def load_db_from_file_and_create_if_not_exists(file_path: str) -> Optional[VectorStore]:
    """
    Loads a chat embeddings database from a file path, creating it if it doesn't exist.

    Args:
        file_path: The path to the file to load embeddings from.

    Returns:
        The loaded vector store, or None if loading fails.
    """
    with st.spinner("Loading chat embeddings..."):
        try:
            db = load_chat_embeddings(file_path)
            print("success")
        except RuntimeError:
            print("not found")
            create_and_save_chat_embeddings(file_path)
            db = load_chat_embeddings(file_path)
    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
        return None
    return db


 def load_dir_chat_embeddings(file_path: str) -> Optional[VectorStore]:
    """Loads chat embeddings from a directory.

    Args:
         file_path: The directory to load embeddings from.

     Returns:
         The loaded vector store, or None if loading fails.
    """
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = OpenAIEmbeddings()
    try:
        db = FAISS.load_local(
            folder_path="directory_embeddings", index_name=name, embeddings=embeddings
        )
        st.success("Embeddings loaded successfully.")
    except Exception:
        st.warning("Loading embeddings failed. Please try again.")
        return None
    return db


 def doc_loader(file_path: str) -> Document:
    """Loads a document from a file path.

    Args:
        file_path: The path to the file to load.

    Returns:
        A list of documents.
    """
    file_path = Path(file_path)
    if file_path.suffix == ".pdf":
        text = pdf_to_text(file_path)
    else:
        with open(file_path, "rb") as f:
            text = f.read()
    return Document(page_content=text.decode("utf-8"))


 def create_and_save_chat_embeddings(file_path: str) -> None:
    """Creates and saves chat embeddings for a file.

    Args:
        file_path: The path to the file to create embeddings for.
    """
    doc = doc_loader(file_path)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    chunks = text_splitter.split_text(doc.page_content)
    docs = [Document(page_content=chunk) for chunk in chunks]
    embeddings = OpenAIEmbeddings()
    head, tail = os.path.split(file_path)
    name = tail.split(".")[0]
    db = FAISS.from_documents(docs, embeddings)
    db.save_local(folder_path="directory_embeddings", index_name=name)
    print(f"Embeddings saved to directory_embeddings/{name}.faiss")


 def load_chat_embeddings(file_path: str) -> FAISS:
    """Loads chat embeddings from a file path.

    Args:
        file_path: The path to the file to load embeddings from.

    Returns:
        A FAISS vector store.
    """
    embeddings = OpenAIEmbeddings()
    head, tail = os.path.split(file_path)
    name = tail.split(".")[0]
    try:
        db = FAISS.load_local(
            folder_path="directory_embeddings", index_name=name, embeddings=embeddings
        )
        print("Embeddings loaded successfully.")
    except Exception as e:
        print(e)
        raise RuntimeError("Embeddings could not be loaded.")
    return db


 def qa_from_db(
    query: str,
    db: VectorStore,
    llm: BaseChatModel,
    hypothetical: bool = False,
    k: int = 4,
 ) -> Tuple[str, str]:
    """Queries the database and returns the answer and sources.

    Args:
         query: The query to ask the database.
         db: The database to query.
         llm: The language model to use for generating the answer.
         hypothetical: Whether to use hypothetical document embeddings.
         k: The number of documents to retrieve.

    Returns:
        A tuple of the answer and source documents.
    """
    if hypothetical:
        docs = db.similarity_search(query, k=k)
    else:
        docs = db.similarity_search(query, k=k)
    source_documents = "\n\n".join(
        [f"Page: {i+1} \n{doc.page_content}" for i, doc in enumerate(docs)]
    )
    prompt = f"""
    Use the following pieces of context to answer the question at the end.
    If you don't know the answer, just say that you don't know, don't try to make up an answer.
    
    {source_documents}

    Question: {query}
    """
    answer = llm.invoke(prompt).content
    return answer, source_documents
