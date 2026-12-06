# GitaGPT – AI-Powered Bhagavad Gita Wisdom Assistant

**Ancient Wisdom. Modern Understanding.**

GitaGPT is a Python-based AI/ML project that connects Bhagavad Gita teachings with everyday life.

Users enter a personal concern. The application retrieves three semantically relevant verses and generates an AI-powered explanation using a language model.

## Features
- Natural-language question input
- Semantic search across 701 Bhagavad Gita verses
- Retrieval of the top three matching verses
- Sanskrit text, transliteration and English translation
- AI-generated explanations using Qwen 2.5 0.5B
- Interactive command-line interface

## Architecture
1. User submits a question.
2. Sentence Transformers generates a query embedding.
3. Cosine similarity ranks the verse embeddings.
4. The top three verses are retrieved.
5. Qwen generates an explanation based on the question and retrieved verses.
6. Results are displayed in the terminal.

## Technology Stack
- Python
- PyTorch
- Hugging Face Transformers
- Sentence Transformers
- Qwen2.5-0.5B-Instruct
- all-MiniLM-L6-v2
- Pandas and NumPy
- Git and GitHub

## Project Structure
```text
gitagpt/
├── main.py
├── src/
│   ├── __init__.py
│   ├── retrieval.py
│   └── response_generator.py
├── data/
│   └── processed/
│       ├── bhagavad_gita_master.csv
│       └── verse_embeddings.npy
├── requirements.txt
├── README.md
└── .gitignore
```

## Setup

Clone the repository:
```bash
git clone https://github.com/rajeevini-k/gitagpt.git
cd gitagpt
```

Install dependencies:
```bash
pip install -r requirements.txt
```

Place the authorized dataset and embedding files inside `data/processed/`.

Run the application:
```bash
python main.py
```

The Hugging Face models are downloaded on first use. An internet connection is required for the initial download.

## Dataset
The processed dataset contains 701 Bhagavad Gita verses and 21 columns. The embedding matrix has a shape of (701, 384).

The dataset and embeddings are not included in this repository. Obtain them from an authorized source and verify redistribution permissions.

## Limitations
- Semantic similarity does not guarantee direct relevance.
- AI-generated explanations may contain inaccuracies.
- Explanations are interpretations, not direct scripture quotations.
- The current application retrieves three verses per question.

## Future Improvements
- Improve retrieval relevance and evaluation.
- Add multilingual support.
- Include additional trusted translations and commentaries.
- Add conversation history and follow-up questions.
- Evaluate generated responses for factual accuracy.

## Author
**Rajeevini K**

[GitHub](https://github.com/rajeevini-k) | [GitaGPT Repository](https://github.com/rajeevini-k/gitagpt)

---
GitaGPT is an educational self-learning project. It does not replace original scriptures or traditional commentaries.
