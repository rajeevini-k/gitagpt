# GitaGPT – AI-Powered Bhagavad Gita Wisdom Assistant

**Ancient Wisdom. Modern Understanding.**

GitaGPT is an AI/ML project that connects Bhagavad Gita teachings with everyday life.

Users describe a personal concern, and the application retrieves three potentially relevant verses using semantic search. A language model then generates a simple explanation.

## Features
- Natural-language input
- Semantic search across 701 Bhagavad Gita verses
- Retrieval of the top three matching verses
- Sanskrit text, transliteration and English translation
- AI-generated explanations
- Interactive Streamlit interface

## How It Works
1. User enters a question or concern.
2. Sentence Transformers converts the question into an embedding.
3. Cosine similarity compares it with precomputed verse embeddings.
4. The top three matching verses are retrieved.
5. The question and verses are passed to the language model.
6. The model generates an explanation.
7. Streamlit displays the results.

## Technology Stack
| Component | Technology |
|---|---|
| Programming | Python |
| Web framework | Streamlit |
| Data processing | Pandas, NumPy |
| Embedding model | all-MiniLM-L6-v2 |
| Language model | Qwen2.5-0.5B-Instruct |
| Deep learning | PyTorch |
| Model integration | Hugging Face Transformers |
| Version control | Git, GitHub |

## Project Structure
```text
gitagpt/
├── app.py
├── src/
│   ├── __init__.py
│   ├── retrieval.py
│   └── response_generator.py
├── data/processed/
│   ├── bhagavad_gita_master.csv
│   └── verse_embeddings.npy
├── README.md
└── .gitignore
```

## Dataset
The processed dataset contains 701 Bhagavad Gita verses and 21 columns.
The embedding matrix has a shape of (701, 384).

The dataset and embeddings are maintained separately and are not included in this public repository. Obtain them from an authorized source and place them in data/processed/. Verify redistribution permissions before sharing them.

## Installation and Setup

### 1. Clone the repository
```bash
git clone https://github.com/rajeevini-k/gitagpt.git
cd gitagpt
```

### 2. Create a virtual environment
```bash
python -m venv venv
```

### 3. Activate the environment
Windows:
```bash
venv\Scripts\activate
```
macOS/Linux:
```bash
source venv/bin/activate
```

### 4. Install dependencies
```bash
pip install streamlit torch transformers sentence-transformers pandas numpy
```

### 5. Add the required data files
Place bhagavad_gita_master.csv and verse_embeddings.npy inside data/processed/.

### 6. Run the application
```bash
streamlit run app.py
```

The Hugging Face models are downloaded on first use. An internet connection is required for the initial download.

## Example Use Case
**User question:**
"I am struggling with anger and overthinking. How can I handle these feelings?"

GitaGPT retrieves potentially relevant verses and generates an explanation connecting their teachings to the user's concern.

## Limitations
- Semantic similarity does not guarantee direct relevance.
- AI-generated explanations may contain inaccuracies.
- Explanations are interpretations, not direct quotations from the Bhagavad Gita.
- The current MVP retrieves three verses per query.
- Explanation quality may vary with the small language model.

## Future Improvements
- Improve verse retrieval accuracy.
- Add multilingual support.
- Include additional trusted translations and commentaries.
- Add conversation history and follow-up questions.
- Implement retrieval and response evaluation.
- Deploy on a persistent hosting platform.

## Author
**Rajeevini K**

GitHub: https://github.com/rajeevini-k

Project: https://github.com/rajeevini-k/gitagpt

---
GitaGPT is an educational self-learning project. It does not replace original scriptures, traditional commentaries or qualified guidance.
