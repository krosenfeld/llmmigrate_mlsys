
import os
import sys
from langchain.llm import LLM
from langchain.chains import PromptChain, QAChain
from langchain.embeddings import OpenAIEmbeddings
from langchain.indexes import FAISS

# ...

def generate_answer(db=None, llm_model=None, hypothetical=False):
    user_message = st.session_state.text_input
    if db and user_message.strip() != "":
        with st.spinner("Generating answer..."):
            print("About to call API")
            qa_chain = QAChain(llm_model)
            sys_message, sources = qa_chain.generate_answer(user_message, db, hypothetical)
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
            db = FAISS.load_local(folder_path="directory_embeddings", index_name=file_path, embeddings=OpenAIEmbeddings())
            print("success")
        except RuntimeError:
            print("not found")
            create_and_save_chat_embeddings(file_path)
            db = FAISS.load_local(folder_path="directory_embeddings", index_name=file_path, embeddings=OpenAIEmbeddings())
    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    return db


def load_dir_chat_embeddings(file_path):
    name = os.path.split(file_path)[1].split(".")[0]
    try:
        db = FAISS.load_local(folder_path="directory_embeddings", index_name=name, embeddings=OpenAIEmbeddings())
        st.success("Embeddings loaded successfully.")
    except Exception:
        st.warning("Loading embeddings failed. Please try again.")
        return None

    return db


def process_text(text, llm_model):
    prompt_chain = PromptChain(llm_model)
    output = prompt_chain.generate_text(text)
    return output


# ...
