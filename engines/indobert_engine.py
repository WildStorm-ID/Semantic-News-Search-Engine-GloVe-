"""IndoBERT contextual embedding search engine (Mean Pooling)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

DEFAULT_MODEL_NAME = "indobenchmark/indobert-base-p1"
EMBEDDING_DIM = 768


def mean_pooling(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Hitung mean pooling pada last_hidden_state dengan memperhatikan attention_mask."""
    input_mask_expanded = (
        attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    )
    sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, dim=1)
    sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask


def build_document_texts(df: pd.DataFrame) -> list[str]:
    """Susun teks input IndoBERT dari judul, tag, dan awal konten berita."""
    tag_cols = [col for col in df.columns if col.lower().startswith("tag")]
    titles = df["Judul"].fillna("").astype(str).tolist()
    contents = df["Content"].fillna("").astype(str).tolist()

    if tag_cols:
        tags_list = df[tag_cols].fillna("").astype(str).agg(" ".join, axis=1).tolist()
    else:
        tags_list = [""] * len(df)

    texts: list[str] = []
    for title, tags, content in zip(titles, tags_list, contents):
        tags_clean = " ".join(tags.split())
        content_head = content[:600]
        if tags_clean:
            texts.append(f"{title}. {tags_clean}. {content_head}")
        else:
            texts.append(f"{title}. {content_head}")
    return texts


class IndoBERTSearchEngine:
    """Engine pencarian semantik berbasis IndoBERT Contextual Embedding."""

    def __init__(
        self,
        df: pd.DataFrame,
        cache_path: str | Path,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str | None = None,
        max_length: int = 96,
        batch_size: int = 64,
        auto_build: bool = True,
        max_docs: int | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> None:
        self.df = df
        self.cache_path = Path(cache_path)
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()

        self.doc_embeddings: np.ndarray | None = None

        if self._try_load_cache(max_docs=max_docs):
            return

        if auto_build:
            self.build_and_save_embeddings(max_docs=max_docs, progress_callback=progress_callback)

    def _try_load_cache(self, max_docs: int | None = None) -> bool:
        """Muat cache embedding jika tersedia dan ukurannya kompatibel."""
        if not self.cache_path.exists():
            return False
        arr = np.load(self.cache_path)
        if arr.ndim == 2 and arr.shape[1] == EMBEDDING_DIM and 0 < arr.shape[0] <= len(self.df):
            if max_docs is not None and arr.shape[0] < min(max_docs, len(self.df)):
                return False
            self.doc_embeddings = arr[:max_docs].astype(np.float32, copy=False) if max_docs else arr.astype(np.float32, copy=False)
            return True
        return False

    @torch.inference_mode()
    def encode_texts(
        self,
        texts: list[str],
        batch_size: int | None = None,
        max_length: int | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> np.ndarray:
        """Encode daftar teks menjadi vektor 768d ternormalisasi L2."""
        bs = batch_size or self.batch_size
        ml = max_length or self.max_length
        total = len(texts)
        all_embeddings = np.zeros((total, EMBEDDING_DIM), dtype=np.float32)

        for start in range(0, total, bs):
            end = min(start + bs, total)
            batch_texts = texts[start:end]
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=ml,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            outputs = self.model(**encoded)
            pooled = mean_pooling(outputs.last_hidden_state, encoded["attention_mask"])
            normalized = F.normalize(pooled, p=2, dim=1)
            all_embeddings[start:end] = normalized.cpu().numpy().astype(np.float32)

            if progress_callback is not None:
                progress_callback(end, total)

        return all_embeddings

    def build_and_save_embeddings(
        self,
        max_docs: int | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> np.ndarray:
        """Bangun embedding dokumen dataset (atau subset max_docs) dan simpan ke .npy."""
        target_df = self.df.iloc[:max_docs] if max_docs is not None else self.df
        texts = build_document_texts(target_df)
        embeddings = self.encode_texts(
            texts,
            batch_size=self.batch_size,
            max_length=self.max_length,
            progress_callback=progress_callback,
        )
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.cache_path, embeddings)
        self.doc_embeddings = embeddings
        return embeddings

    def search(self, query: str, top_k: int = 5) -> dict[str, Any]:
        """Jalankan pencarian semantik IndoBERT untuk satu query."""
        if self.doc_embeddings is None:
            raise RuntimeError(
                f"Embedding dokumen belum tersedia di {self.cache_path}. "
                "Jalankan build_and_save_embeddings() terlebih dahulu."
            )

        t0 = time.perf_counter()
        query_stripped = str(query).strip()
        if not query_stripped:
            return {
                "query": "",
                "indices": np.array([], dtype=np.int64),
                "scores": np.zeros(len(self.df), dtype=np.float32),
                "has_matches": False,
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
            }

        query_vec = self.encode_texts([query_stripped], batch_size=1, max_length=self.max_length)[0]
        # Embedding sudah L2-normalized sehingga dot product == cosine similarity.
        scores = self.doc_embeddings @ query_vec
        top_indices = np.argsort(scores)[::-1][:top_k]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "query": query_stripped,
            "indices": top_indices,
            "scores": scores,
            "has_matches": True,
            "latency_ms": latency_ms,
        }
