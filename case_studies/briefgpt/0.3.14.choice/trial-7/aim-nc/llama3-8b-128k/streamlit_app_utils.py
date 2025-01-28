
import PyPDF2
from io import StringIO
from langchain.chat_models import LLaMA
from langchain.embeddings import UseEmbeddings
from langchain.utils import ChatUtils
import streamlit as st

# ... other imports and code ...

def process_summarize_button(file_or_transcript, use_gpt_4, find_clusters, file=True):
    # ... rest of the function ...
    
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
            find_clusters
        )
    
    else:
        summary = doc_to_final_summary(
            doc, 
            10, 
            initial_prompt_list, 
            final_prompt_list, 
            use_gpt_4
        )

    st.markdown(summary, unsafe_allow_html=True)
    with open(f"summaries/{name}_summary.txt", "w") as f:
        f.write(summary)
    st.text(f" Summary saved to summaries/{name}_summary.txt")

def create_chat_model_for_summary(use_gpt_4):
    if use_gpt_4:
        return LLaMA(model_name="gpt-4o")
    else:
        return LLaMA(model_name="gpt-4o-mini")

# ... other code ...

