import pandas as pd
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "dataset_fiqh_haid.csv"


df = pd.read_csv(
    DATA_PATH,
    sep=";",
    encoding="cp1252",  
    engine="python",
    encoding_errors="replace"  
)

df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

def clean_text(text):
    text = str(text).lower()
    text = text.replace("syara", "syara'")
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["pertanyaan"] = df["pertanyaan"].apply(clean_text)

df.to_csv(
    BASE_DIR / "data" / "dataset_haid_clean.csv",
    index=False,
    encoding="utf-8"
)

print("✅ dataset_clean.csv berhasil dibuat dengan aman!")