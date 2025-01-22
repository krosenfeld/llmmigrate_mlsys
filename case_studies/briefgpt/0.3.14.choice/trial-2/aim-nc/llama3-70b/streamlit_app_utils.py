
import PyPDF2
from io import StringIO
from langchain.llm import ChatOpenAI, LLM
from langchain.embeddings import OpenAIEmbeddings
from langchain.chat_models import ChatModel

# ... (other imports remain the same)

def pdf_to_text(pdf_file):
    # ... (no changes in this function)

def check_gpt_4():
    try:
        llm = ChatOpenAI(model_name="gpt-4o")
        llm.call_as_llm("Hi")
        return True
    except Exception:
        return False

# ... (other functions remain the same, with minor updates to use the new langchain API)

def create_chat_model_for_summary(use_gpt_4):
    if use_gpt_4:
        llm = ChatOpenAI(model_name="gpt-4o")
    else:
        llm = ChatOpenAI()
    return llm

# ... (other functions remain the same)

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
            db = LLM.load_local(index_name=file_path, embeddings=OpenAIEmbeddings())
            print("success")
        except RuntimeError:
            print("not found")
            create_and_save_chat_embeddings(file_path)
            db = LLM.load_local(index_name=file_path, embeddings=OpenAIEmbeddings())
    if db:
        st.success("Loaded successfully! Start a chat below.")
    else:
        st.warning("Something went wrong... failed to load chat embeddings.")
    return db

def load_dir_chat_embeddings(file_path):
    name = os.path.split(file_path)[1].split(".")[0]
    try:
        db = LLM.load_local(folder_path="directory_embeddings", index_name=name, embeddings=OpenAIEmbeddings())
        st.success("Embeddings loaded successfully.")
    except Exception:
        st.warning("Loading embeddings failed. Please try again.")
        return None

    return db
