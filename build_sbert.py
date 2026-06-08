import pandas as pd
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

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
# LOAD SBERT MODEL
# =========================
model = SentenceTransformer("all-MiniLM-L6-v2")

# =========================
# ENCODE QUESTIONS
# =========================
embeddings = model.encode(
    questions,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

# =========================
# SAVE EMBEDDINGS
# =========================
np.save(MODEL_DIR / "sbert_embeddings.npy", embeddings)

print("✅ SBERT embeddings berhasil dibuat")
print("SBERT shape:", embeddings.shape)
