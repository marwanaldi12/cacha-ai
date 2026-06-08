import pandas as pd
import numpy as np
import pickle
import subprocess
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# =========================
# CONFIG & PATH
# =========================
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "dataset_haid_clean.csv"
MODEL_DIR = BASE_DIR / "models"

TOP_N = 10          # kandidat TF-IDF
TOP_K = 3           # top jawaban ditampilkan
OLLAMA_MODEL = "tinyllama"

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
sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
dataset_embeddings = np.load(MODEL_DIR / "sbert_embeddings.npy")

print("TF-IDF & SBERT loaded")

# =========================
# HYBRID SEARCH (TOP-3)
# =========================
def hybrid_search(query, top_n=TOP_N):
    query_clean = query.lower()

    # --- TF-IDF ---
    query_vec = tfidf_vectorizer.transform([query_clean])
    tfidf_scores = cosine_similarity(query_vec, tfidf_matrix)[0]
    top_indices = tfidf_scores.argsort()[-top_n:][::-1]

    # --- SBERT ---
    query_embedding = sbert_model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    candidate_embeddings = dataset_embeddings[top_indices]
    sbert_scores = cosine_similarity(
        [query_embedding],
        candidate_embeddings
    )[0]

    # --- Ranking ---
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

    return results

# =========================
# OLLAMA (RAG GENERATION)
# =========================
def ask_ollama(user_query, retrieved_results):
    context = ""
    for i, res in enumerate(retrieved_results, start=1):
        context += f"""
Sumber {i}:
{res['answer']}
"""

    prompt = f"""
Kamu adalah asisten fiqih Islam.
Jawab PERTANYAAN hanya berdasarkan teks SUMBER di bawah.
JANGAN menambah hukum baru atau beropini.
Jika jawabannya tidak ditemukan, katakan:
"Jawaban tidak ditemukan dalam referensi."

PERTANYAAN:
{user_query}

SUMBER:
{context}

JAWABAN (maksimal 4 kalimat, bahasa sederhana):
"""

    process = subprocess.Popen(
        ["ollama", "run", OLLAMA_MODEL],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8"
    )

    output, error = process.communicate(prompt)

    if error:
        return "Terjadi kesalahan saat memanggil Ollama."

    return output.strip()

# =========================
# MAIN LOOP
# =========================
if __name__ == "__main__":
    print("\n=== CHATBOT FIQIH (HYBRID + TINYLLAMA) ===")

    while True:
        user_query = input("\nMasukkan pertanyaan (ketik 'exit' untuk keluar): ")
        if user_query.lower() == "exit":
            break

        retrieved = hybrid_search(user_query)

        print("\n🔎 Hasil Retrieval (Top-3):")
        for i, r in enumerate(retrieved, start=1):
            print(f"[{i}] {r['matched_question']}")

        print("\n🤖 Jawaban (TinyLlama):\n")
        final_answer = ask_ollama(user_query, retrieved)
        print(final_answer)
