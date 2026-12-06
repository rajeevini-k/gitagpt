import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.retrieval import load_retrieval_resources, semantic_search
from src.response_generator import generate_gita_response

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

def main():
    print("\n" + "=" * 55)
    print("       GitaGPT - Bhagavad Gita Wisdom Assistant")
    print("=" * 55)
    print("Explore Bhagavad Gita teachings through AI.")
    print("Type exit to quit.\n")

    print("Loading verse dataset and retrieval model...")
    master_df, embedding_model, normalized_embeddings = load_retrieval_resources()

    print("Loading language model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float32
    )
    model.eval()
    print("\nGitaGPT is ready!\n")

    while True:
        question = input("What is on your mind?\n> ").strip()

        if question.lower() in ["exit", "quit"]: 
            print("\nThank you for exploring GitaGPT. Goodbye!")
            break

        if not question:
            print("Please enter a concern.\n")
            continue

        try:
            verses = semantic_search(
                query=question,
                master_df=master_df,
                embedding_model=embedding_model,
                normalized_embeddings=normalized_embeddings,
                top_k=3
            )

            print("\n" + "=" * 55)
            print("RELEVANT BHAGAVAD GITA VERSES")
            print("=" * 55)

            for _, verse in verses.iterrows():
                print(f"\n{verse['verse_reference']} - {verse['title']}")
                print("\nSanskrit:")
                print(verse["text"])
                print("\nTransliteration:")
                print(verse["transliteration"])
                print("\nEnglish Translation:")
                print(verse["translation_clean"])
                print("-" * 55)

            print("\nGITAGPT EXPLANATION\n")
            response = generate_gita_response(
                question, verses, model, tokenizer
            )
            print(response)

            print("\nNote: AI explanations are interpretations, not direct scripture quotations.\n")

        except Exception as error:
            print(f"An error occurred: {error}\n")


if __name__ == "__main__":
    main()
