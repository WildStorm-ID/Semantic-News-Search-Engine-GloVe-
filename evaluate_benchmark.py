"""Batch evaluation and journal figure generator: GloVe + TF-IDF vs IndoBERT."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from engines import (
    GloveSearchEngine,
    IndoBERTSearchEngine,
    load_and_prepare_dataset,
)

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "datasets" / "indonesian_news_clean.csv"
GLOVE_PATH = BASE_DIR / "datasets" / "glove_50dim_wiki.id.case.text.txt"
INDOBERT_CACHE_PATH = BASE_DIR / "datasets" / "indobert_doc_embeddings.npy"
OUTPUT_DIR = BASE_DIR / "benchmark_outputs"

# Kueri benchmark lintas kategori + kata kunci topik untuk evaluasi relevansi otomatis.
BENCHMARK_QUERIES: list[dict[str, Any]] = [
    {
        "id": "Q01",
        "category": "Ekonomi",
        "query": "harga bahan pokok naik menjelang ramadan",
        "relevant_terms": ["harga", "sembako", "bahan pokok", "beras", "cabai", "ramadan", "pangan"],
    },
    {
        "id": "Q02",
        "category": "Ekonomi",
        "query": "kebijakan suku bunga bank indonesia dan inflasi",
        "relevant_terms": ["suku bunga", "bi rate", "bank indonesia", "inflasi", "moneter"],
    },
    {
        "id": "Q03",
        "category": "Ekonomi",
        "query": "nilai tukar rupiah melemah terhadap dolar amerika",
        "relevant_terms": ["rupiah", "dolar", "kurs", "nilai tukar", "melemah"],
    },
    {
        "id": "Q04",
        "category": "Politik & Hukum",
        "query": "korupsi dana bantuan sosial dan penegakan hukum",
        "relevant_terms": ["korupsi", "bansos", "bantuan sosial", "kpk", "tersangka", "hukum"],
    },
    {
        "id": "Q05",
        "category": "Politik & Hukum",
        "query": "pemilihan umum presiden dan rekapitulasi suara kpu",
        "relevant_terms": ["pemilu", "pilpres", "presiden", "kpu", "suara", "rekapitulasi"],
    },
    {
        "id": "Q06",
        "category": "Politik & Hukum",
        "query": "revisi undang undang dan aksi demonstrasi mahasiswa",
        "relevant_terms": ["undang", "ruu", "dpr", "demo", "demonstrasi", "mahasiswa"],
    },
    {
        "id": "Q07",
        "category": "Olahraga",
        "query": "timnas indonesia lolos ke piala asia",
        "relevant_terms": ["timnas", "indonesia", "piala asia", "sepak bola", "shin tae yong"],
    },
    {
        "id": "Q08",
        "category": "Olahraga",
        "query": "prestasi atlet bulu tangkis indonesia di kejuaraan dunia",
        "relevant_terms": ["bulu tangkis", "badminton", "pbsi", "juara", "kejuaraan"],
    },
    {
        "id": "Q09",
        "category": "Teknologi",
        "query": "kecerdasan buatan dan transformasi digital industri",
        "relevant_terms": ["kecerdasan buatan", "ai", "digital", "teknologi", "otomatisasi"],
    },
    {
        "id": "Q10",
        "category": "Teknologi",
        "query": "kebocoran data pribadi dan keamanan siber nasional",
        "relevant_terms": ["data", "siber", "hacker", "peretasan", "keamanan", "bssn"],
    },
    {
        "id": "Q11",
        "category": "Sosial & Bencana",
        "query": "bencana banjir di jakarta dan evakuasi warga",
        "relevant_terms": ["banjir", "jakarta", "evakuasi", "warga", "pengungsi", "bpbd"],
    },
    {
        "id": "Q12",
        "category": "Sosial & Bencana",
        "query": "gempa bumi bermagnitudo besar mengguncang wilayah indonesia",
        "relevant_terms": ["gempa", "bmkg", "magnitudo", "tsunami", "korban"],
    },
    {
        "id": "Q13",
        "category": "Kesehatan",
        "query": "lonjakan kasus demam berdarah dan pencegahan nyamuk",
        "relevant_terms": ["demam berdarah", "dbd", "nyamuk", "kesehatan", "rumah sakit"],
    },
    {
        "id": "Q14",
        "category": "Pendidikan",
        "query": "program beasiswa kuliah dan seleksi masuk perguruan tinggi",
        "relevant_terms": ["beasiswa", "kuliah", "mahasiswa", "kampus", "perguruan tinggi", "snbt"],
    },
    {
        "id": "Q15",
        "category": "Kontekstual / Parafrase",
        "query": "dampak pemanasan global terhadap gagal panen petani",
        "relevant_terms": ["iklim", "pemanasan", "el nino", "kekeringan", "panen", "petani", "pangan"],
    },
]


def is_doc_relevant(row: pd.Series, relevant_terms: list[str]) -> bool:
    """Evaluasi relevansi biner berdasarkan kemunculan konsep topik pada judul/tag/konten."""
    haystack = (
        f"{row.get('_title_clean', '')} "
        f"{row.get('_tags_clean', '')} "
        f"{row.get('_content_clean', '')[:500]}"
    )
    hits = sum(1 for term in relevant_terms if term in haystack)
    return hits >= 2


def compute_ranking_metrics(relevances: list[int], k: int = 5) -> dict[str, float]:
    """Hitung Precision@K, MRR@K, dan NDCG@K dari daftar relevansi biner."""
    rel_k = relevances[:k]
    precision_at_k = sum(rel_k) / max(len(rel_k), 1)

    mrr = 0.0
    for rank, rel in enumerate(rel_k, start=1):
        if rel == 1:
            mrr = 1.0 / rank
            break

    dcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(rel_k, start=1))
    ideal_rels = sorted(rel_k, reverse=True)
    idcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(ideal_rels, start=1))
    ndcg = dcg / idcg if idcg > 0 else 0.0

    return {
        f"precision@{k}": precision_at_k,
        f"mrr@{k}": mrr,
        f"ndcg@{k}": ndcg,
    }


def generate_charts(df_per_query: pd.DataFrame, df_summary: pd.DataFrame, out_dir: Path) -> None:
    """Buat grafik perbandingan beresolusi 300 DPI untuk artikel jurnal."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    palette = {"GloVe + TF-IDF": "#4C72B0", "IndoBERT": "#DD8452"}

    # 1. Grouped Bar Chart: Precision@5, MRR@5, NDCG@5
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    metrics_melt = pd.DataFrame({
        "Metrik": ["Precision@5", "MRR@5", "NDCG@5", "Precision@5", "MRR@5", "NDCG@5"],
        "Model": [
            "GloVe + TF-IDF", "GloVe + TF-IDF", "GloVe + TF-IDF",
            "IndoBERT", "IndoBERT", "IndoBERT",
        ],
        "Skor": [
            df_per_query["glove_precision@5"].mean(),
            df_per_query["glove_mrr@5"].mean(),
            df_per_query["glove_ndcg@5"].mean(),
            df_per_query["indobert_precision@5"].mean(),
            df_per_query["indobert_mrr@5"].mean(),
            df_per_query["indobert_ndcg@5"].mean(),
        ],
    })
    bar_ax = sns.barplot(data=metrics_melt, x="Metrik", y="Skor", hue="Model", palette=palette, ax=ax)
    for container in bar_ax.containers:
        bar_ax.bar_label(container, fmt="%.3f", padding=3, fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_title("Perbandingan Kualitas Peringkat: GloVe + TF-IDF vs IndoBERT", pad=12, fontweight="bold")
    ax.set_ylabel("Rata-rata Skor")
    ax.set_xlabel("")
    ax.legend(title="Model", loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "chart_1_retrieval_metrics.png", dpi=300)
    plt.close(fig)

    # 2. Latency Comparison (Boxplot + Mean annotations)
    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
    lat_df = pd.DataFrame({
        "Model": (["GloVe + TF-IDF"] * len(df_per_query)) + (["IndoBERT"] * len(df_per_query)),
        "Latency (ms)": pd.concat([df_per_query["glove_latency_ms"], df_per_query["indobert_latency_ms"]], ignore_index=True),
    })
    sns.boxplot(data=lat_df, x="Model", y="Latency (ms)", hue="Model", palette=palette, legend=False, ax=ax)
    sns.stripplot(data=lat_df, x="Model", y="Latency (ms)", color="black", alpha=0.5, size=5, ax=ax)
    ax.set_title("Distribusi Waktu Eksekusi Kueri (Query Latency)", pad=12, fontweight="bold")
    ax.set_ylabel("Latency (ms)")
    ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(out_dir / "chart_2_latency_comparison.png", dpi=300)
    plt.close(fig)

    # 3. Cosine Similarity Top-5 & Jaccard Overlap per Query
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    x = np.arange(len(df_per_query))
    width = 0.35
    ax.bar(x - width / 2, df_per_query["glove_top5_cosine"], width, label="GloVe Top-5 Cosine", color="#4C72B0")
    ax.bar(x + width / 2, df_per_query["indobert_top5_cosine"], width, label="IndoBERT Top-5 Cosine", color="#DD8452")
    ax.plot(x, df_per_query["jaccard@5"], color="#55A868", marker="o", linewidth=2, label="Jaccard Overlap@5")
    ax.set_xticks(x)
    ax.set_xticklabels(df_per_query["query_id"], rotation=0)
    ax.set_ylim(0, 1.08)
    ax.set_title("Skor Cosine Similarity Top-5 vs Overlap Hasil (Jaccard@5)", pad=12, fontweight="bold")
    ax.set_ylabel("Skor")
    ax.set_xlabel("ID Kueri Uji")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "chart_3_similarity_and_overlap.png", dpi=300)
    plt.close(fig)

    # 4. Category-wise NDCG@5 Comparison
    cat_df = (
        df_per_query.groupby("category", as_index=False)[["glove_ndcg@5", "indobert_ndcg@5"]]
        .mean()
        .melt(id_vars="category", var_name="Model", value_name="NDCG@5")
    )
    cat_df["Model"] = cat_df["Model"].replace({
        "glove_ndcg@5": "GloVe + TF-IDF",
        "indobert_ndcg@5": "IndoBERT",
    })
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    cat_ax = sns.barplot(data=cat_df, x="category", y="NDCG@5", hue="Model", palette=palette, ax=ax)
    for container in cat_ax.containers:
        cat_ax.bar_label(container, fmt="%.2f", padding=2, fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_title("Perbandingan NDCG@5 Berdasarkan Kategori Berita", pad=12, fontweight="bold")
    ax.set_ylabel("Rata-rata NDCG@5")
    ax.set_xlabel("Kategori")
    plt.xticks(rotation=20, ha="right")
    ax.legend(title="Model")
    fig.tight_layout()
    fig.savefig(out_dir / "chart_4_category_performance.png", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark GloVe + TF-IDF vs IndoBERT.")
    parser.add_argument("--top-k", type=int, default=5, help="Jumlah dokumen teratas untuk evaluasi.")
    parser.add_argument("--batch-size", type=int, default=64, help="Ukuran batch encoding IndoBERT.")
    parser.add_argument("--max-length", type=int, default=96, help="Panjang token maksimum IndoBERT.")
    parser.add_argument(
        "--max-docs",
        type=int,
        default=1000,
        help="Jumlah dokumen untuk benchmark (0 = seluruh dataset 67k; default 1000 agar cepat di CPU).",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Memuat dataset dari {CSV_PATH}...")
    df_full = load_and_prepare_dataset(CSV_PATH)
    max_docs = None if args.max_docs <= 0 else min(args.max_docs, len(df_full))
    df = df_full.iloc[:max_docs].copy() if max_docs is not None else df_full
    print(f"      Total dokumen penuh: {len(df_full):,} | Korpus benchmark: {len(df):,}")

    print(f"[2/4] Membangun/memuat baseline GloVe + TF-IDF...")
    glove_engine = GloveSearchEngine(df, GLOVE_PATH)

    print(f"[3/4] Memuat model IndoBERT & cache vektor ({INDOBERT_CACHE_PATH})...")
    t_start = time.perf_counter()

    def _progress(done: int, total: int) -> None:
        if done % (args.batch_size * 4) == 0 or done == total:
            elapsed = time.perf_counter() - t_start
            rate = done / max(elapsed, 1e-6)
            eta = (total - done) / max(rate, 1e-6)
            print(f"      Encoding IndoBERT: {done:,}/{total:,} ({done/total*100:.1f}%) | ETA: {eta/60:.1f} mnt")

    indobert_engine = IndoBERTSearchEngine(
        df,
        cache_path=INDOBERT_CACHE_PATH,
        batch_size=args.batch_size,
        max_length=args.max_length,
        auto_build=True,
        max_docs=max_docs,
        progress_callback=_progress,
    )

    print(f"[4/4] Menjalankan evaluasi pada {len(BENCHMARK_QUERIES)} kueri uji (Top-{args.top_k})...")
    per_query_rows: list[dict[str, Any]] = []
    qualitative_rows: list[dict[str, Any]] = []

    for item in BENCHMARK_QUERIES:
        qid = item["id"]
        category = item["category"]
        query = item["query"]
        rel_terms = item["relevant_terms"]

        g_res = glove_engine.search(query, top_k=args.top_k)
        b_res = indobert_engine.search(query, top_k=args.top_k)

        g_idx = g_res["indices"].tolist()
        b_idx = b_res["indices"].tolist()

        g_rels = [1 if is_doc_relevant(df.iloc[i], rel_terms) else 0 for i in g_idx]
        b_rels = [1 if is_doc_relevant(df.iloc[i], rel_terms) else 0 for i in b_idx]

        g_metrics = compute_ranking_metrics(g_rels, k=args.top_k)
        b_metrics = compute_ranking_metrics(b_rels, k=args.top_k)

        overlap = len(set(g_idx) & set(b_idx))
        union = len(set(g_idx) | set(b_idx))
        jaccard = overlap / union if union > 0 else 0.0

        per_query_rows.append({
            "query_id": qid,
            "category": category,
            "query": query,
            "glove_latency_ms": round(g_res["latency_ms"], 2),
            "indobert_latency_ms": round(b_res["latency_ms"], 2),
            "glove_top5_cosine": round(float(np.mean(g_res["glove_scores"][g_idx])), 4) if g_idx else 0.0,
            "indobert_top5_cosine": round(float(np.mean(b_res["scores"][b_idx])), 4) if b_idx else 0.0,
            f"glove_precision@{args.top_k}": round(g_metrics[f"precision@{args.top_k}"], 4),
            f"indobert_precision@{args.top_k}": round(b_metrics[f"precision@{args.top_k}"], 4),
            f"glove_mrr@{args.top_k}": round(g_metrics[f"mrr@{args.top_k}"], 4),
            f"indobert_mrr@{args.top_k}": round(b_metrics[f"mrr@{args.top_k}"], 4),
            f"glove_ndcg@{args.top_k}": round(g_metrics[f"ndcg@{args.top_k}"], 4),
            f"indobert_ndcg@{args.top_k}": round(b_metrics[f"ndcg@{args.top_k}"], 4),
            f"overlap@{args.top_k}": overlap,
            f"jaccard@{args.top_k}": round(jaccard, 4),
            "glove_oov_tokens": len(g_res["missing_tokens"]),
        })

        for rank in range(args.top_k):
            g_i = g_idx[rank] if rank < len(g_idx) else None
            b_i = b_idx[rank] if rank < len(b_idx) else None
            qualitative_rows.append({
                "query_id": qid,
                "query": query,
                "rank": rank + 1,
                "glove_title": df.iloc[g_i]["Judul"] if g_i is not None else "",
                "glove_combined_score": round(float(g_res["combined_scores"][g_i]), 4) if g_i is not None else 0.0,
                "glove_cosine": round(float(g_res["glove_scores"][g_i]), 4) if g_i is not None else 0.0,
                "indobert_title": df.iloc[b_i]["Judul"] if b_i is not None else "",
                "indobert_cosine": round(float(b_res["scores"][b_i]), 4) if b_i is not None else 0.0,
            })

    df_per_query = pd.DataFrame(per_query_rows)
    df_qualitative = pd.DataFrame(qualitative_rows)

    summary_rows = [
        {
            "model": "GloVe 50d + TF-IDF",
            "mean_latency_ms": round(df_per_query["glove_latency_ms"].mean(), 2),
            "mean_top5_cosine": round(df_per_query["glove_top5_cosine"].mean(), 4),
            f"mean_precision@{args.top_k}": round(df_per_query[f"glove_precision@{args.top_k}"].mean(), 4),
            f"mean_mrr@{args.top_k}": round(df_per_query[f"glove_mrr@{args.top_k}"].mean(), 4),
            f"mean_ndcg@{args.top_k}": round(df_per_query[f"glove_ndcg@{args.top_k}"].mean(), 4),
            f"mean_jaccard@{args.top_k}": round(df_per_query[f"jaccard@{args.top_k}"].mean(), 4),
        },
        {
            "model": "IndoBERT Base P1 (768d)",
            "mean_latency_ms": round(df_per_query["indobert_latency_ms"].mean(), 2),
            "mean_top5_cosine": round(df_per_query["indobert_top5_cosine"].mean(), 4),
            f"mean_precision@{args.top_k}": round(df_per_query[f"indobert_precision@{args.top_k}"].mean(), 4),
            f"mean_mrr@{args.top_k}": round(df_per_query[f"indobert_mrr@{args.top_k}"].mean(), 4),
            f"mean_ndcg@{args.top_k}": round(df_per_query[f"indobert_ndcg@{args.top_k}"].mean(), 4),
            f"mean_jaccard@{args.top_k}": round(df_per_query[f"jaccard@{args.top_k}"].mean(), 4),
        },
    ]
    df_summary = pd.DataFrame(summary_rows)

    df_per_query.to_csv(OUTPUT_DIR / "benchmark_per_query.csv", index=False)
    df_summary.to_csv(OUTPUT_DIR / "benchmark_summary.csv", index=False)
    df_qualitative.to_csv(OUTPUT_DIR / "benchmark_top5_qualitative.csv", index=False)

    generate_charts(df_per_query, df_summary, OUTPUT_DIR)

    print("\n=== RINGKASAN BENCHMARK ===")
    print(df_summary.to_string(index=False))
    print(f"\nSeluruh tabel dan grafik 300 DPI tersimpan di: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
