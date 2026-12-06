
import numpy as np
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"

DATASET_PATH = DATA_DIR / "bhagavad_gita_master.csv"
EMBEDDINGS_PATH = DATA_DIR / "verse_embeddings.npy"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_retrieval_resources():

    master_df = pd.read_csv(DATASET_PATH)
    embeddings = np.load(EMBEDDINGS_PATH)

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL_NAME
    )

    normalized_embeddings = embeddings / np.linalg.norm(
        embeddings,
        axis=1,
        keepdims=True
    )

    return master_df, embedding_model, normalized_embeddings


def semantic_search(
    query,
    master_df,
    embedding_model,
    normalized_embeddings,
    top_k=3
):

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )[0]

    similarities = normalized_embeddings @ query_embedding

    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = master_df.iloc[top_indices].copy()
    results["similarity_score"] = similarities[top_indices]

    return results.reset_index(drop=True)
