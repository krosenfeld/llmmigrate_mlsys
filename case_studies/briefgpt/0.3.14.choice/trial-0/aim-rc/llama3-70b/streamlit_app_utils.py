
FILENAME: libs/langchain.py

import os
import sys
from langchain.llm import OpenAIEmbeddings, FAISS
from langchain.utils import summary_prompt_creator, doc_loader, qa_from_db

def validate_input(file_or_transcript, use_gpt_4):
    if file_or_transcript is None:
        raise ValueError("Please upload a file or enter a YouTube URL.")
    if not validate_api_key():
        raise RuntimeError("Key not valid or API is down.")
    if use_gpt_4 and not check_gpt_4():
        raise RuntimeError("Key not valid for GPT-4.")

def validate_doc_size(doc):
    if not token_limit(doc, 800000):
        raise ValueError("File or transcript too big!")
    if not token_minimum(doc, 2000):
        raise ValueError("File or transcript too small!")

def process_file(file_or_transcript, use_gpt_4, find_clusters=False):
    with st.spinner("Summarizing... please wait..."):
        doc = doc_loader(file_or_transcript)
        map_prompt = file_map
        combine_prompt = file_combine
        head, tail = os.path.split(file_or_transcript)
        name = tail.split(".")[0]

        llm = create_chat_model_for_summary(use_gpt_4)
        initial_prompt_list = summary_prompt_creator(map_prompt, "text", llm)
        final_prompt_list = summary_prompt_creator(combine_prompt, "text", llm)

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

def generate_answer(db=None, llm_model=None, hypothetical=False):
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

def load_db_from_file_and_create_if_not_exists(file_path):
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

def load_dir_chat_embeddings(file_path):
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
