import pandas as pd
import numpy as np
import pickle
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
# CONFIG
# =========================
TOP_N = 10      # kandidat TF-IDF
TOP_K = 3       # jumlah hasil ditampilkan

# Threshold Not Found
MIN_SBERT_SCORE = 0.40
MIN_TFIDF_SCORE = 0.05

# =========================
# LOAD DATASET
# =========================
df = pd.read_csv(DATA_PATH)

questions = df["pertanyaan"].astype(str).tolist()
answers = df["jawaban"].astype(str).tolist()
references = df["referensi"].astype(str).tolist()

print("Jumlah data:", len(questions))

# =========================
# LOAD TF-IDF
# =========================
with open(MODEL_DIR / "tfidf_vectorizer.pkl", "rb") as f:
    tfidf_vectorizer = pickle.load(f)

with open(MODEL_DIR / "tfidf_matrix.pkl", "rb") as f:
    tfidf_matrix = pickle.load(f)

# =========================
# LOAD SBERT
# =========================
model = SentenceTransformer("all-MiniLM-L6-v2")
dataset_embeddings = np.load(MODEL_DIR / "sbert_embeddings.npy")

print("TF-IDF & SBERT loaded")

# =========================
# HYBRID SEARCH FUNCTION
# =========================
def hybrid_search(query, top_n=TOP_N):

    # ---------- TF-IDF ----------
    query_clean = query.lower()

    query_vec = tfidf_vectorizer.transform([query_clean])

    tfidf_scores = cosine_similarity(
        query_vec,
        tfidf_matrix
    )[0]

    top_indices = tfidf_scores.argsort()[-top_n:][::-1]

    # ---------- SBERT ----------
    query_embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    candidate_embeddings = dataset_embeddings[top_indices]

    sbert_scores = cosine_similarity(
        [query_embedding],
        candidate_embeddings
    )[0]

    # ---------- RANKING ----------
    ranked = sorted(
        zip(top_indices, sbert_scores),
        key=lambda x: x[1],
        reverse=True
    )

    results = []

    for idx, sbert_score in ranked[:TOP_K]:
        results.append({
            "matched_question": questions[idx],
            "answer": answers[idx],
            "reference": references[idx],
            "tfidf_score": float(tfidf_scores[idx]),
            "sbert_score": float(sbert_score)
        })

    # =========================
    # NOT FOUND DETECTION
    # =========================
    best_result = results[0]

    if (
        best_result["sbert_score"] < MIN_SBERT_SCORE
        and
        best_result["tfidf_score"] < MIN_TFIDF_SCORE
    ):
        return {
            "query": query,
            "status": "not_found",
            "message": (
                "Maaf, pertanyaan atau jawaban "
                "tidak ditemukan dalam basis pengetahuan fiqih."
            )
        }

    return {
        "query": query,
        "status": "found",
        "results": results
    }

# =========================
# TEST MANUAL
# =========================
if __name__ == "__main__":

    print("\n=== TEST HYBRID TF-IDF + SBERT (TOP-3) ===")

    while True:

        user_query = input(
            "\nMasukkan pertanyaan (ketik 'exit' untuk keluar): "
        )

        if user_query.lower() == "exit":
            break

        result = hybrid_search(user_query)

        # =========================
        # NOT FOUND
        # =========================
        if result["status"] == "not_found":

            print("\n❌", result["message"])

            continue

        # =========================
        # DISPLAY RESULT
        # =========================
        print("\n🔎 Jawaban paling relevan:\n")

        for i, res in enumerate(
            result["results"],
            start=1
        ):

            print(f"▶️ Jawaban {i}")

            print("Pertanyaan dataset:")
            print(res["matched_question"])

            print(
                f"📊 TF-IDF score: "
                f"{res['tfidf_score']:.4f}"
            )

            print(
                f"📊 SBERT score : "
                f"{res['sbert_score']:.4f}"
            )

            print("📖 Jawaban:")
            print(res["answer"])

            print("📚 Referensi:")
            print(res["reference"])

            print("-" * 60)