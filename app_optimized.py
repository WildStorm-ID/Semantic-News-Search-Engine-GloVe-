from pathlib import Path

import pandas as pd
import streamlit as st

from engines import (
    GloveSearchEngine,
    IndoBERTSearchEngine,
    load_and_prepare_dataset,
)
from engines.glove_engine import VECTOR_SIZE


# ==================================================
# 1. KONFIGURASI
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
GLOVE_PATH = BASE_DIR / "datasets" / "glove_50dim_wiki.id.case.text.txt"
CSV_PATH = BASE_DIR / "datasets" / "indonesian_news_clean.csv"
INDOBERT_CACHE_PATH = BASE_DIR / "datasets" / "indobert_doc_embeddings.npy"

SAMPLE_QUERIES = [
    "harga bahan pokok naik menjelang ramadan",
    "kebijakan suku bunga bank indonesia dan inflasi",
    "timnas indonesia lolos piala asia",
    "kecerdasan buatan dan transformasi digital",
    "bencana banjir di jakarta dan evakuasi warga",
    "korupsi dana bansos dan penegakan hukum",
]

st.set_page_config(
    page_title="Semantic News Search - GloVe vs IndoBERT",
    page_icon="📰",
    layout="wide",
)

st.title("📰 Semantic News Search Engine")
st.caption(
    "Perbandingan Static Embedding (GloVe 50d + TF-IDF) vs "
    "Contextual Embedding (IndoBERT Base P1)"
)


# ==================================================
# 2. MEMUAT DATASET & ENGINE PENCARIAN
# ==================================================


@st.cache_resource(show_spinner="Memuat dan membersihkan dataset berita...")
def get_dataset() -> pd.DataFrame:
    return load_and_prepare_dataset(CSV_PATH)


@st.cache_resource(show_spinner="Membangun indeks pencarian GloVe + TF-IDF...")
def get_glove_engine(_df: pd.DataFrame) -> GloveSearchEngine:
    return GloveSearchEngine(_df, GLOVE_PATH, vector_size=VECTOR_SIZE)


@st.cache_resource(show_spinner="Memuat model IndoBERT (indobenchmark/indobert-base-p1)...")
def get_indobert_engine(_df: pd.DataFrame) -> IndoBERTSearchEngine:
    return IndoBERTSearchEngine(
        _df,
        cache_path=INDOBERT_CACHE_PATH,
        auto_build=False,
    )


try:
    df_news = get_dataset()
    glove_engine = get_glove_engine(df_news)
except Exception as error:
    st.error(f"Gagal mempersiapkan baseline GloVe + TF-IDF: {error}")
    st.stop()

try:
    indobert_engine = get_indobert_engine(df_news)
    indobert_ready = indobert_engine.doc_embeddings is not None
    indobert_error = None
except Exception as error:
    indobert_engine = None
    indobert_ready = False
    indobert_error = str(error)


# ==================================================
# 3. METRIK RINGKAS & SIDEBAR
# ==================================================

col1, col2, col3, col4 = st.columns(4)
col1.metric("Jumlah berita", f"{len(df_news):,}")
col2.metric("Dimensi GloVe", f"{VECTOR_SIZE}d")
col3.metric("Dimensi IndoBERT", "768d")
if indobert_ready:
    indexed_n = indobert_engine.doc_embeddings.shape[0]
    cache_status = f"Siap ({indexed_n:,} dok)" if indexed_n < len(df_news) else "Siap (Full)"
else:
    cache_status = "Belum dibangun"
col4.metric("Status Cache IndoBERT", cache_status)

top_k = st.sidebar.slider(
    "Jumlah hasil pencarian (Top-K)",
    min_value=1,
    max_value=20,
    value=5,
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Baseline:** GloVe 50d (Judul 65%, Konten 25%, Tag 10%) + TF-IDF.\n\n"
    "**IndoBERT:** `indobenchmark/indobert-base-p1` dengan Mean Pooling "
    "pada *last hidden state* (768d)."
)


def render_news_card(
    rank: int,
    row: pd.Series,
    metrics: list[tuple[str, str]],
    overlap_note: str | None = None,
) -> None:
    """Tampilkan satu kartu hasil berita."""
    title = row["Judul"]
    link = row["Link"]

    with st.container(border=True):
        st.markdown(f"#### #{rank} — {title}")
        if overlap_note:
            st.caption(f"🔗 {overlap_note}")

        cols = st.columns(len(metrics))
        for col, (label, val) in zip(cols, metrics):
            col.metric(label, val)

        metadata = []
        if row.get("Waktu", ""):
            metadata.append(f"Tanggal: {row['Waktu']}")
        if row.get("source", ""):
            metadata.append(f"Sumber: {row['source']}")
        if metadata:
            st.caption(" | ".join(metadata))

        if link.startswith(("http://", "https://")):
            st.link_button("Buka berita asli", link)

        content = row.get("Content", "")
        if content:
            with st.expander("Lihat cuplikan konten"):
                st.write(content[:800] + ("..." if len(content) > 800 else ""))


# ==================================================
# 4. TABS ANTARMUKA
# ==================================================

tab_compare, tab_single = st.tabs([
    "⚖️ Side-by-Side Comparison (GloVe vs IndoBERT)",
    "🔍 Pencarian Tunggal (GloVe + TF-IDF)",
])


with tab_compare:
    st.subheader("Komparasi Peringkat: Static vs Contextual Embedding")

    if not indobert_ready:
        if indobert_error:
            st.error(f"Gagal memuat model IndoBERT: {indobert_error}")
        else:
            st.warning(
                f"Cache vektor dokumen IndoBERT belum ditemukan di `{INDOBERT_CACHE_PATH.name}`. "
                "Jalankan `python evaluate_benchmark.py` atau klik tombol di bawah untuk membangunnya."
            )
            if st.button("⚙️ Bangun Cache Embedding IndoBERT Sekarang"):
                progress_bar = st.progress(0.0, text="Memulai encoding dokumen IndoBERT...")

                def _update_progress(done: int, total: int) -> None:
                    progress_bar.progress(done / max(total, 1), text=f"Encoding {done:,}/{total:,} dokumen...")

                indobert_engine.build_and_save_embeddings(progress_callback=_update_progress)
                st.success("Cache embedding IndoBERT selesai dibangun!")
                st.rerun()

    selected_sample = st.selectbox(
        "Pilih contoh kueri uji (opsional):",
        ["-- Ketik kueri sendiri --"] + SAMPLE_QUERIES,
    )

    with st.form("compare_form"):
        default_q = "" if selected_sample == "-- Ketik kueri sendiri --" else selected_sample
        compare_query = st.text_input(
            "Masukkan kueri untuk dibandingkan",
            value=default_q,
            placeholder="Contoh: kebijakan suku bunga bank indonesia dan inflasi",
        )
        compare_submitted = st.form_submit_button("⚖️ Bandingkan Kedua Model")

    if compare_submitted:
        if not compare_query.strip():
            st.warning("Masukkan kata kunci terlebih dahulu.")
        elif not indobert_ready:
            st.error("Cache IndoBERT belum siap. Bangun cache terlebih dahulu.")
        else:
            glove_res = glove_engine.search(compare_query, top_k=top_k)
            indobert_res = indobert_engine.search(compare_query, top_k=top_k)

            glove_idx_list = glove_res["indices"].tolist()
            indobert_idx_list = indobert_res["indices"].tolist()

            overlap_set = set(glove_idx_list) & set(indobert_idx_list)
            union_set = set(glove_idx_list) | set(indobert_idx_list)
            jaccard = len(overlap_set) / len(union_set) if union_set else 0.0

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Latency GloVe + TF-IDF", f"{glove_res['latency_ms']:.1f} ms")
            m2.metric("Latency IndoBERT", f"{indobert_res['latency_ms']:.1f} ms")
            m3.metric(f"Overlap Top-{top_k}", f"{len(overlap_set)} / {top_k}")
            m4.metric("Jaccard Similarity", f"{jaccard:.2f}")

            glove_rank_map = {idx: r for r, idx in enumerate(glove_idx_list, start=1)}
            indobert_rank_map = {idx: r for r, idx in enumerate(indobert_idx_list, start=1)}

            col_left, col_right = st.columns(2)

            with col_left:
                st.markdown("### 📘 GloVe 50d + TF-IDF (Static)")
                if not glove_res["has_matches"]:
                    st.warning("Tidak ada kata kueri yang cocok dengan kosakata GloVe/TF-IDF.")
                else:
                    for rank, idx in enumerate(glove_idx_list, start=1):
                        row = df_news.iloc[idx]
                        note = (
                            f"Juga muncul di IndoBERT (#{indobert_rank_map[idx]})"
                            if idx in indobert_rank_map
                            else None
                        )
                        render_news_card(
                            rank=rank,
                            row=row,
                            metrics=[
                                ("Skor Gabungan", f"{glove_res['combined_scores'][idx]:.4f}"),
                                ("Cosine GloVe", f"{glove_res['glove_scores'][idx]:.4f}"),
                                ("Cosine TF-IDF", f"{glove_res['tfidf_scores'][idx]:.4f}"),
                            ],
                            overlap_note=note,
                        )

            with col_right:
                st.markdown("### 🤖 IndoBERT Base P1 (Contextual)")
                for rank, idx in enumerate(indobert_idx_list, start=1):
                    row = df_news.iloc[idx]
                    note = (
                        f"Juga muncul di GloVe (#{glove_rank_map[idx]})"
                        if idx in glove_rank_map
                        else None
                    )
                    render_news_card(
                        rank=rank,
                        row=row,
                        metrics=[
                            ("Cosine IndoBERT", f"{indobert_res['scores'][idx]:.4f}"),
                        ],
                        overlap_note=note,
                    )


with tab_single:
    with st.form("search_form"):
        query = st.text_input(
            "Masukkan kata kunci atau kalimat",
            placeholder="Contoh: harga bahan pokok naik",
        )
        submitted = st.form_submit_button("🔍 Cari Berita")

    if submitted:
        res = glove_engine.search(query, top_k=top_k)

        if not res["query_clean"]:
            st.warning("Masukkan kata kunci terlebih dahulu.")
            st.stop()

        if not res["has_matches"]:
            st.warning(
                "Tidak ada kata query yang cocok dengan kosakata model "
                "atau indeks TF-IDF. Coba kata lain."
            )
            st.stop()

        st.subheader(f"Hasil pencarian: {query}")
        st.caption(
            f"Urutan menggunakan skor gabungan GloVe dan TF-IDF "
            f"(Latency: {res['latency_ms']:.1f} ms)."
        )

        for rank, idx in enumerate(res["indices"], start=1):
            row = df_news.iloc[idx]
            render_news_card(
                rank=rank,
                row=row,
                metrics=[
                    ("Skor gabungan", f"{res['combined_scores'][idx]:.4f}"),
                    ("Cosine GloVe", f"{res['glove_scores'][idx]:.4f}"),
                    ("Cosine TF-IDF", f"{res['tfidf_scores'][idx]:.4f}"),
                ],
            )

        with st.expander("📊 Detail teknis GloVe dan TF-IDF"):
            st.write("Kata query yang ditemukan dalam model GloVe:")
            st.write(res["known_tokens"] or "Tidak ada")

            st.write("Kata yang tidak ditemukan dalam GloVe:")
            st.write(res["missing_tokens"] or "Tidak ada")

            if res["known_tokens"]:
                st.write("Vektor kata (50 dimensi):")
                vectors = {
                    word: glove_engine.glove_model.get(
                        word, glove_engine.glove_model.get(word.capitalize())
                    )
                    for word in res["known_tokens"]
                }
                st.dataframe(pd.DataFrame(vectors).T, use_container_width=True)
