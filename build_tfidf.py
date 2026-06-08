import pandas as pd
import pickle
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer

# =========================
# PATH SETUP
# =========================
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "dataset_haid_clean.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

# =========================
# LOAD DATASET
# =========================
df = pd.read_csv(DATA_PATH)
questions = df["pertanyaan"].astype(str).tolist()

print(f"Jumlah data: {len(questions)}")

# =========================
# TF-IDF VECTORIZER
# =========================
tfidf_vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95
)

tfidf_matrix = tfidf_vectorizer.fit_transform(questions)

# =========================
# SAVE MODEL
# =========================
with open(MODEL_DIR / "tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(tfidf_vectorizer, f)

with open(MODEL_DIR / "tfidf_matrix.pkl", "wb") as f:
    pickle.dump(tfidf_matrix, f)

print("✅ TF-IDF model berhasil dibuat")
print("TF-IDF shape:", tfidf_matrix.shape)
