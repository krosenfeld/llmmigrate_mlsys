
FILENAME: libs/langchain.py

def create_chat_model(use_gpt_4):
    llm = create_llm_model_for_summary(use_gpt_4)
    return llm

def doc_loader(file_or_transcript):
    # implement doc loading logic here
    pass

def summary_prompt_creator(prompt, prompt_type, llm):
    # implement prompt creation logic here
    pass

def doc_to_final_summary(doc, num_sentences, initial_prompts, final_prompts, use_gpt_4, find_clusters=False):
    # implement summary generation logic here
    pass

def validate_doc_size(doc, max_tokens=800000, min_tokens=2000):
    if not token_limit(doc, max_tokens) or not token_minimum(doc, min_tokens):
        return False
    return True

def validate_input(file_or_transcript, use_gpt_4):
    if file_or_transcript is None:
        raise ValueError("Please upload a file or enter a YouTube URL.")
    if not validate_api_key():
        raise ValueError("Key not valid or API is down.")
    if use_gpt_4 and not check_gpt_4():
        raise ValueError("Key not valid for GPT-4.")
    return True

def generate_answer(db, llm_model, hypothetical=False):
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

def process_file_or_transcript(file_or_transcript, use_gpt_4, find_clusters=False):
    if not validate_input(file_or_transcript, use_gpt_4):
        return
    with st.spinner("Summarizing... please wait..."):
        doc = doc_loader(file_or_transcript)
        map_prompt = file_map if isinstance(file_or_transcript, str) else youtube_map
        combine_prompt = file_combine if isinstance(file_or_transcript, str) else youtube_combine
        head, tail = os.path.split(file_or_transcript) if isinstance(file_or_transcript, str) else ("", "")
        name = tail.split(".")[0] if isinstance(file_or_transcript, str) else str(file_or_transcript)[30:44].strip()
        
        llm = create_chat_model(use_gpt_4)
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
