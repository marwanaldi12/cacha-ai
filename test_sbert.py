import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# =========================
# PATH SETUP
# =========================
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "dataset_haid_clean.csv"
MODEL_DIR = BASE_DIR / "models"

# =========================
# LOAD DATASET
# =========================
df = pd.read_csv(DATA_PATH)

questions = df["pertanyaan"].astype(str).tolist()
answers = df["jawaban"].astype(str).tolist()
references = df["referensi"].astype(str).tolist()

print("Jumlah data:", len(questions))

# =========================
# LOAD SBERT MODEL
# =========================
model = SentenceTransformer("all-MiniLM-L6-v2")

# =========================
# LOAD PRECOMPUTED EMBEDDINGS
# =========================
dataset_embeddings = np.load(MODEL_DIR / "sbert_embeddings.npy")

print("SBERT embeddings loaded")

# =========================
# FUNGSI PENCARIAN SBERT
# =========================
def sbert_search(query):
    query_embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    similarities = cosine_similarity(
        [query_embedding],
        dataset_embeddings
    )[0]

    best_idx = similarities.argmax()

    return {
        "query": query,
        "matched_question": questions[best_idx],
        "answer": answers[best_idx],
        "reference": references[best_idx],
        "similarity": similarities[best_idx]
    }

# =========================
# TEST MANUAL
# =========================
if __name__ == "__main__":
    print("\n=== TEST SBERT ===")
    while True:
        user_query = input("\nMasukkan pertanyaan (ketik 'exit' untuk keluar): ")
        if user_query.lower() == "exit":
            break

        result = sbert_search(user_query)

        print("\n🔎 Pertanyaan cocok:")
        print(result["matched_question"])
        print(f"📊 Similarity: {result['similarity']:.4f}")

        print("\n📖 Jawaban:")
        print(result["answer"])

        print("\n📚 Referensi:")
        print(result["reference"])
