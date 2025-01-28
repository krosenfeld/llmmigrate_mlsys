
def validate_input(file_or_transcript, use_gpt_4):
    """
    Validates the user input, and displays warnings if the input is invalid

    :param file_or_transcript: The file uploaded by the user or the YouTube URL entered by the user

    :param use_gpt_4: Whether the user wants to use GPT-4

    :return: True if the input is valid, False otherwise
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


def process_file_or_transcript(file_or_transcript, map_prompt, combine_prompt, name):
    doc = doc_loader(file_or_transcript)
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


def process_file(file_or_transcript):
    head, tail = os.path.split(file_or_transcript)
    name = tail.split(".")[0]
    map_prompt = file_map
    combine_prompt = file_combine
    process_file_or_transcript(file_or_transcript, map_prompt, combine_prompt, name)


def process_youtube_url(youtube_url):
    name = str(youtube_url)[30:44].strip()
    map_prompt = youtube_map
    combine_prompt = youtube_combine
    process_file_or_transcript(youtube_url, map_prompt, combine_prompt, name)


def process_input(file_or_transcript, use_gpt_4, find_clusters):
    if not validate_input(file_or_transcript, use_gpt_4):
        return

    with st.spinner("Summarizing... please wait..."):
        if isinstance(file_or_transcript, str) and file_or_transcript.startswith("https://www.youtube.com/"):
            process_youtube_url(file_or_transcript)
        else:
            process_file(file_or_transcript)


def main():
    # ...
    process_input(file_or_transcript, use_gpt_4, find_clusters)
    # ...


if __name__ == "__main__":
    main()
