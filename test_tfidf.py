import pandas as pd
import pickle
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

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

# =========================
# LOAD TF-IDF MODEL
# =========================
with open(MODEL_DIR / "tfidf_vectorizer.pkl", "rb") as f:
    tfidf_vectorizer = pickle.load(f)

with open(MODEL_DIR / "tfidf_matrix.pkl", "rb") as f:
    tfidf_matrix = pickle.load(f)

print("✅ TF-IDF model loaded")
print("Jumlah data:", len(questions))

# =========================
# FUNGSI PENCARIAN TF-IDF
# =========================
def tfidf_search(query):
    query = query.lower()
    query_vec = tfidf_vectorizer.transform([query])
    similarities = cosine_similarity(query_vec, tfidf_matrix)[0]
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
    print("\n=== TEST TF-IDF ===")
    while True:
        user_query = input("\nMasukkan pertanyaan (ketik 'exit' untuk keluar): ")
        if user_query.lower() == "exit":
            break

        result = tfidf_search(user_query)

        print("\n🔎 Pertanyaan cocok:")
        print(result["matched_question"])
        print(f"📊 Similarity: {result['similarity']:.4f}")

        print("\n📖 Jawaban:")
        print(result["answer"])

        print("\n📚 Referensi:")
        print(result["reference"])
