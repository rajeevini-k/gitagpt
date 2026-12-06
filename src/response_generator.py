
import torch


def generate_gita_response(
    user_question,
    retrieved_verses,
    model,
    tokenizer
):

    verse_context = ""

    for _, verse in retrieved_verses.iterrows():

        verse_context += f"""
Reference: {verse['verse_reference']}
Chapter: {verse['title']}
Verse number: {verse['verse_number']}
English translation: {verse['translation_clean']}
"""

    system_prompt = """
You are GitaGPT, a Bhagavad Gita wisdom assistant.

Explain the supplied Bhagavad Gita verses in simple language.

IMPORTANT RULES:

1. Use only the supplied verses as your scriptural basis.
2. Do not claim that a verse teaches something that its
   supplied translation does not support.
3. Distinguish directly relevant verses from indirectly
   related verses.
4. If a verse is only indirectly related, clearly say so.
5. If none of the retrieved verses adequately address
   the user's concern, acknowledge this limitation.
6. Never invent verse references or quotations.
7. Do not present AI interpretations as Krishna's
   direct words.
8. Connect relevant teachings to modern-day situations.
9. Give practical and balanced suggestions.
10. Do not suggest neglecting ordinary responsibilities.

Use this response structure:

1. Understanding your concern
2. Relevant Bhagavad Gita teachings
3. Applying the teachings in today's world
4. Practical takeaway

Keep the explanation simple, compassionate and useful.
"""

    user_prompt = f"""
User's concern:
{user_question}

Retrieved Bhagavad Gita verses:
{verse_context}

Explain how these verses relate to the user's concern.
Do not reproduce the original scripture or translations.
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=700,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_tokens = outputs[0][
        inputs["input_ids"].shape[1]:
    ]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return response.strip()
