"""Baseline GloVe 50d + TF-IDF hybrid search engine."""

from __future__ import annotations

import html
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

VECTOR_SIZE = 50

# Stopword umum. Kata penting seperti "tidak", "tanpa",
# "naik", dan "turun" sengaja tidak dihapus.
STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu",
    "untuk", "pada", "dengan", "atau", "sebagai", "oleh",
    "dalam", "adalah", "juga", "akan", "telah", "sudah",
    "dapat", "bisa", "para", "agar", "karena", "bahwa",
    "saat", "secara", "menjadi", "tersebut", "antara",
    "hingga", "sehingga", "serta", "pun", "ia", "dia",
}


def clean_text(text: Any) -> str:
    """Normalisasi teks dasar tanpa mengubah makna kata."""
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]*>", " ", text)
    text = text.lower()
    tokens = re.findall(r"[^\W_]+", text, flags=re.UNICODE)
    return " ".join(tokens)


def minmax_normalize(scores: np.ndarray) -> np.ndarray:
    """Normalisasi Min-Max skor dalam satu kumpulan hasil query."""
    scores = np.asarray(scores, dtype=np.float32)
    low = float(scores.min())
    high = float(scores.max())
    if high - low < 1e-8:
        return np.zeros_like(scores)
    return (scores - low) / (high - low)


def load_and_prepare_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Muat dan bersihkan dataset berita Indonesia secara konsisten."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {csv_path}")

    df = pd.read_csv(csv_path)
    required_columns = ["Judul", "Content", "Link"]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Kolom dataset tidak ditemukan: {missing}")

    for col in df.columns:
        df[col] = df[col].fillna("").astype(str).str.strip()

    df = df[df["Judul"] != ""].copy()
    df = df.drop_duplicates(subset=["Link"], keep="first")
    df = df.reset_index(drop=True)

    tag_columns = [
        col for col in df.columns
        if re.fullmatch(r"tag\d+", col, flags=re.IGNORECASE)
    ]

    df["_title_clean"] = df["Judul"].map(clean_text)
    df["_content_clean"] = df["Content"].map(clean_text)

    if tag_columns:
        df["_tags_clean"] = df[tag_columns].agg(" ".join, axis=1).map(clean_text)
    else:
        df["_tags_clean"] = ""

    # Judul diulang agar istilah pada judul lebih menonjol pada TF-IDF.
    df["_search_text"] = (
        df["_title_clean"] + " "
        + df["_title_clean"] + " "
        + df["_tags_clean"] + " "
        + df["_content_clean"]
    ).str.strip()

    return df


def load_glove_model(glove_path: str | Path, vector_size: int = VECTOR_SIZE) -> dict[str, np.ndarray]:
    """Muat vektor kata pretrained GloVe dari berkas teks."""
    glove_path = Path(glove_path)
    if not glove_path.exists():
        raise FileNotFoundError(f"Model GloVe tidak ditemukan: {glove_path}")

    embeddings: dict[str, np.ndarray] = {}
    with open(glove_path, "r", encoding="utf-8") as file:
        for line in file:
            values = line.rstrip().split()
            if len(values) != vector_size + 1:
                continue
            word = values[0]
            try:
                vector = np.asarray(values[1:], dtype=np.float32)
            except ValueError:
                continue
            embeddings[word] = vector

    if not embeddings:
        raise ValueError("Model GloVe kosong atau formatnya tidak valid.")
    return embeddings


def average_vector(
    text: str,
    model: dict[str, np.ndarray],
    vector_size: int = VECTOR_SIZE,
    max_tokens: int | None = None,
) -> np.ndarray:
    """Rata-rata vektor kata yang tersedia dalam model GloVe."""
    tokens = text.split()
    if max_tokens is not None:
        tokens = tokens[:max_tokens]

    vectors = []
    for word in tokens:
        if word in STOPWORDS:
            continue
        vector = model.get(word)
        if vector is None:
            vector = model.get(word.capitalize())
        if vector is not None:
            vectors.append(vector)

    if not vectors:
        return np.zeros(vector_size, dtype=np.float32)
    return np.mean(vectors, axis=0).astype(np.float32)


class GloveSearchEngine:
    """Engine pencarian hybrid berbasis GloVe 50d + TF-IDF."""

    def __init__(
        self,
        df: pd.DataFrame,
        glove_path: str | Path,
        vector_size: int = VECTOR_SIZE,
    ) -> None:
        self.df = df
        self.vector_size = vector_size
        self.glove_model = load_glove_model(glove_path, vector_size=vector_size)

        self.tfidf_vectorizer = TfidfVectorizer(
            lowercase=False,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.98,
            max_features=200_000,
            sublinear_tf=True,
            dtype=np.float32,
            token_pattern=r"(?u)\b\w+\b",
        )
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(df["_search_text"])

        self.doc_vectors = np.zeros((len(df), vector_size), dtype=np.float32)
        for i, row in enumerate(
            df[["_title_clean", "_content_clean", "_tags_clean"]].itertuples(index=False, name=None)
        ):
            title, content, tags = row
            title_vec = average_vector(title, self.glove_model, vector_size)
            content_vec = average_vector(content, self.glove_model, vector_size, max_tokens=250)
            tags_vec = average_vector(tags, self.glove_model, vector_size, max_tokens=50)

            parts = [
                (title_vec, 0.65),
                (content_vec, 0.25),
                (tags_vec, 0.10),
            ]
            valid_parts = [(vec, weight) for vec, weight in parts if np.linalg.norm(vec) > 0]
            if valid_parts:
                total_weight = sum(weight for _, weight in valid_parts)
                self.doc_vectors[i] = sum(vec * weight for vec, weight in valid_parts) / total_weight

    def search(self, query: str, top_k: int = 5) -> dict[str, Any]:
        """Jalankan pencarian hybrid GloVe + TF-IDF untuk satu query."""
        t0 = time.perf_counter()
        query_clean = clean_text(query)
        if not query_clean:
            return {
                "query_clean": "",
                "indices": np.array([], dtype=np.int64),
                "combined_scores": np.zeros(len(self.df), dtype=np.float32),
                "glove_scores": np.zeros(len(self.df), dtype=np.float32),
                "tfidf_scores": np.zeros(len(self.df), dtype=np.float32),
                "known_tokens": [],
                "missing_tokens": [],
                "has_matches": False,
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
            }

        tokens = [word for word in query_clean.split() if word not in STOPWORDS]
        known_tokens = [
            word for word in tokens
            if word in self.glove_model or word.capitalize() in self.glove_model
        ]
        missing_tokens = [
            word for word in query_clean.split()
            if word not in self.glove_model and word.capitalize() not in self.glove_model
        ]

        query_vector = average_vector(query_clean, self.glove_model, self.vector_size)
        if np.linalg.norm(query_vector) > 0:
            glove_scores = cosine_similarity(query_vector.reshape(1, -1), self.doc_vectors)[0]
        else:
            glove_scores = np.zeros(len(self.df), dtype=np.float32)

        query_tfidf = self.tfidf_vectorizer.transform([query_clean])
        if query_tfidf.nnz > 0:
            tfidf_scores = cosine_similarity(query_tfidf, self.tfidf_matrix)[0]
        else:
            tfidf_scores = np.zeros(len(self.df), dtype=np.float32)

        if not known_tokens and query_tfidf.nnz == 0:
            return {
                "query_clean": query_clean,
                "indices": np.array([], dtype=np.int64),
                "combined_scores": np.zeros(len(self.df), dtype=np.float32),
                "glove_scores": glove_scores,
                "tfidf_scores": tfidf_scores,
                "known_tokens": known_tokens,
                "missing_tokens": missing_tokens,
                "has_matches": False,
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
            }

        glove_norm = minmax_normalize(glove_scores)
        tfidf_norm = minmax_normalize(tfidf_scores)

        if not known_tokens:
            combined_scores = tfidf_norm
        elif query_tfidf.nnz == 0:
            combined_scores = glove_norm
        else:
            combined_scores = 0.65 * glove_norm + 0.35 * tfidf_norm

        top_indices = np.argsort(combined_scores)[::-1][:top_k]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "query_clean": query_clean,
            "indices": top_indices,
            "combined_scores": combined_scores,
            "glove_scores": glove_scores,
            "tfidf_scores": tfidf_scores,
            "known_tokens": known_tokens,
            "missing_tokens": missing_tokens,
            "has_matches": True,
            "latency_ms": latency_ms,
        }
