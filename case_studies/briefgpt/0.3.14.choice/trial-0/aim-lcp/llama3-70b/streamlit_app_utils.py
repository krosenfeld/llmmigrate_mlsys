
def load_dir_chat_embeddings(file_path):
    name = os.path.split(file_path)[1].split(".")[0]
    embeddings = OpenAIEmbeddings()
    try:
        db = FAISS.load_local(
            folder_path="directory_embeddings", index_name=name, embeddings=embeddings
        )
        st.success("Embeddings loaded successfully.")
    except Exception as e:
        if isinstance(e, RuntimeError):
            create_and_save_chat_embeddings(file_path)
            db = load_chat_embeddings(file_path)
        else:
            st.warning("Loading embeddings failed. Please try again.")
            return None

    return db
