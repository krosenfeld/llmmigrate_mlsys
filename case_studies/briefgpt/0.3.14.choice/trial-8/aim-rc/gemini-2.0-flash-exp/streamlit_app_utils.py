
 import PyPDF2
 from io import StringIO
 import os
 from typing import Optional, Tuple, List, Any
 
 import streamlit as st
 
 from langchain_community.vectorstores import FAISS
 from langchain_openai import ChatOpenAI, OpenAIEmbeddings
 from langchain_core.documents import Document
 
 from langchain_text_splitters import RecursiveCharacterTextSplitter
 
 from chat_utils import (
    load_chat_embeddings,
    create_and_save_chat_embeddings,
    qa_from_db,
    doc_loader,
 )
 
 from my_prompts import file_map, file_combine, youtube_map, youtube_combine
 
 from summary_utils import (
    doc_to_text,
    token_counter,
    summary_prompt_creator,
    doc_to_final_summary,
 )
 
 
 def pdf_to_text(pdf_file: Any) -> str:
    """
    Convert a PDF file to a string of text.
 
    Args:
        pdf_file: The PDF file to convert.
 
    Returns:
        A string of text.
    """
    pdf_reader = PyPDF2.PdfReader(pdf_file)
    text = StringIO()
    for i in range(len(pdf_reader.pages)):
        p = pdf_reader.pages[i]
        text.write(p.extract_text())
    return text.getvalue()
 
 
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
    Validates the OpenAI API key by making a test call.
 
    Args:
        model_name: The model name to use for validation.
 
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
 
 
 def create_chat_model_for_summary(use_gpt_4: bool) -> ChatOpenAI:
    """
    Create a chat model ensuring that the token limit of the overall summary is not exceeded.
 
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
    file_or_transcript: Any, use_gpt_4: bool, find_clusters: bool, file: bool = True
 ) -> None:
    """
    Processes the summarize button, and displays the summary if input and doc size are valid.
 
    Args:
        file_or_transcript: The file uploaded by the user or the transcript from the YouTube URL.
        use_gpt_4: Whether to use GPT-4 or not.
        find_clusters: Whether to find optimal clusters or not, experimental.
        file: Boolean to denote if input is a file or transcript.
 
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
 
 
 def validate_input(file_or_transcript: Any, use_gpt_4: bool) -> bool:
    """
    Validates the user input, and displays warnings if the input is invalid.
 
    Args:
        file_or_transcript: The file uploaded by the user or the YouTube URL entered by the user.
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
    db: Optional[FAISS] = None,
    llm_model: Optional[ChatOpenAI] = None,
    hypothetical: bool = False,
 ) -> Optional[Tuple[str, List[Document]]]:
    """
    Generates an answer based on user input and a vector database.
 
    Args:
        db: The vector database to use for retrieval.
        llm_model: The language model to use for generating answers.
        hypothetical: Whether to use hypothetical document embeddings.
 
    Returns:
        A tuple containing the generated answer and its sources, or None if input is invalid.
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
 
 
 def load_db_from_file_and_create_if_not_exists(file_path: str) -> Optional[FAISS]:
    """
    Loads a FAISS database from a file path and creates it if it doesn't exist.
 
    Args:
        file_path: The path to the file for which to load the database.
 
    Returns:
        The loaded FAISS database, or None if loading fails.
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
    return db
 
 
 def load_dir_chat_embeddings(file_path: str) -> Optional[FAISS]:
    """
    Loads FAISS embeddings from a directory.
 
    Args:
        file_path: The directory path where embeddings are stored.
 
    Returns:
        The loaded FAISS database, or None if loading fails.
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
