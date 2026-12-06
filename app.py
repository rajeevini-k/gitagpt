
import streamlit as st
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM

from src.retrieval import load_retrieval_resources, semantic_search
from src.response_generator import generate_gita_response


st.set_page_config(
    page_title="GitaGPT",
    page_icon="🕉️",
    layout="wide"
)


@st.cache_resource
def load_resources():

    master_df, embedding_model, normalized_embeddings = (
        load_retrieval_resources()
    )

    model_name = "Qwen/Qwen2.5-0.5B-Instruct"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32
    )

    model.eval()

    return (
        master_df,
        embedding_model,
        normalized_embeddings,
        model,
        tokenizer
    )


st.title("🕉️ GitaGPT")
st.subheader("Ancient Wisdom. Modern Understanding.")

st.write(
    "Share what you are going through. "
    "Explore relevant teachings from the Bhagavad Gita "
    "and understand how they may apply to your life."
)

st.divider()

user_question = st.text_area(
    "What is on your mind?",
    placeholder="Example: I am struggling with anger and overthinking...",
    height=120
)

if st.button("Find Wisdom", type="primary"):

    if not user_question.strip():
        st.warning("Please enter your concern first.")

    else:
        try:
            with st.spinner(
                "Loading GitaGPT and exploring relevant verses..."
            ):

                (
                    master_df,
                    embedding_model,
                    normalized_embeddings,
                    model,
                    tokenizer
                ) = load_resources()

                retrieved_verses = semantic_search(
                    query=user_question,
                    master_df=master_df,
                    embedding_model=embedding_model,
                    normalized_embeddings=normalized_embeddings,
                    top_k=3
                )

                st.subheader("📖 Relevant Bhagavad Gita Verses")

                for _, verse in retrieved_verses.iterrows():

                    with st.expander(
                        f"{verse['verse_reference']} — {verse['title']}",
                        expanded=True
                    ):

                        st.markdown("**Sanskrit**")
                        st.write(verse["text"])

                        st.markdown("**Transliteration**")
                        st.write(verse["transliteration"])

                        st.markdown("**English Translation**")
                        st.write(verse["translation_clean"])

                st.subheader("✨ GitaGPT's Explanation")

                response = generate_gita_response(
                    user_question,
                    retrieved_verses,
                    model,
                    tokenizer
                )

                st.markdown(response)

                st.caption(
                    "AI-generated explanations are interpretations "
                    "of the retrieved teachings, not direct quotations "
                    "from the Bhagavad Gita."
                )

        except Exception as error:
            st.error(f"Something went wrong: {error}")
