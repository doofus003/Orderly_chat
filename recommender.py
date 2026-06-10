# recommender.py

import pandas as pd
import numpy as np
import requests

DATA_FILE = "data/engineered_menu.csv"
EMBED_MODEL = "nomic-embed-text"
EMBED_ENDPOINT = "http://localhost:11434/api/embed"

# Global caches
_embeddings = None
_texts = None
_df = None


def embed_text(text):
    """Embed any text using local Ollama."""
    r = requests.post(
        EMBED_ENDPOINT,
        json={"model": EMBED_MODEL, "input": text}
    )
    data = r.json()

    # nomic-embed-text responses vary; handle all:
    if "embedding" in data:
        return np.array(data["embedding"])
    if "embeddings" in data:
        return np.array(data["embeddings"][0])
    if "data" in data and isinstance(data["data"], list) and "embedding" in data["data"][0]:
        return np.array(data["data"][0]["embedding"])

    print("Unexpected embed response:", data)
    return None


def prepare_embeddings():
    """Loads CSV + builds embeddings ONCE."""
    global _embeddings, _texts, _df

    if _embeddings is not None:
        return _embeddings, _texts, _df

    _df = pd.read_csv(DATA_FILE)
    _texts = _df["Item"].astype(str).tolist()
    embeddings_list = []

    print("Preparing item embeddings...")

    for item in _texts:
        emb = embed_text(item)
        if emb is None or len(emb) == 0:
            print(f"Empty embedding for '{item}', skipping...")
            continue
        embeddings_list.append(emb)

    if len(embeddings_list) == 0:
        raise ValueError("No embeddings generated. Check Ollama.")

    _embeddings = np.stack(embeddings_list)

    print("Embeddings ready:", _embeddings.shape)
    return _embeddings, _texts, _df


def keyword_fallback(query, df):
    """Fallback: keyword search in item names."""
    q = query.lower()

    keywords = [
        "spicy", "hot", "sweet", "grilled", "crispy", "vegan",
        "vegetarian", "beef", "chicken", "fish", "side", "snack"
    ]

    # Check special keywords first
    for kw in keywords:
        if kw in q:
            hits = df[df["Item"].str.lower().str.contains(kw)]
            if len(hits) > 0:
                return hits.iloc[0].to_dict()

    # General substring fallback
    for word in q.split():
        if len(word) > 3:
            hits = df[df["Item"].str.lower().str.contains(word)]
            if len(hits) > 0:
                return hits.iloc[0].to_dict()

    return None


def recommend_item(query):
    """Returns (item_name, item_details, confidence)"""
    embeddings, texts, df = prepare_embeddings()

    query_emb = embed_text(query)
    if query_emb is None or len(query_emb) == 0:
        return None, None, 0.0

    # Cosine similarity
    sims = embeddings @ query_emb / (np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query_emb))
    idx = int(np.argmax(sims))
    best_score = float(sims[idx])

    # Convert cosine (-1..1) to rough confidence (0..1)
    confidence = (best_score + 1) / 2

    # If similarity is too weak → keyword fallback
    if confidence < 0.35:
        fb = keyword_fallback(query, df)
        if fb is not None:
            return fb["Item"], fb, 0.55  # medium confidence

    # Normal best match
    row = df.iloc[idx].to_dict()
    return texts[idx], row, confidence
