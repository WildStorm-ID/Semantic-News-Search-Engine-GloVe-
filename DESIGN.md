# design.md — Semantic News Search Engine: GloVe vs IndoBERT Benchmark

## 1. Project Context & Objective
Repositori ini adalah pengembangan lanjutan dari proyek *Semantic News Search Engine* berbasis **GloVe 50d + TF-IDF (Hybrid Search)** menggunakan dataset berita Bahasa Indonesia (`datasets/indonesian_news_clean.csv` dengan ~67.168 baris dokumen) dan pretrained GloVe (`datasets/glove_50dim_wiki.id.case.text.txt`).

**Tujuan Branch Baru (`feat/indobert-comparison`):**
1. Mempertahankan mesin pencarian lama (**GloVe + TF-IDF**) sebagai *baseline*.
2. Menambahkan engine pencarian berbasis **IndoBERT** (`indobenchmark/indobert-base-p1` atau `sentence-transformers` berbasis IndoBERT) menggunakan *Contextual Embedding* (Mean Pooling dari *last hidden state*).
3. Menyediakan mode **Side-by-Side Comparison** di antarmuka Streamlit untuk membandingkan hasil peringkat dan skor *Cosine Similarity* antara **GloVe (Static Embedding)** vs **IndoBERT (Contextual Embedding)** pada kueri yang sama.
4. Menyediakan skrip evaluasi batch (`evaluate_benchmark.py`) untuk mengekspor tabel metrik kuantitatif dan grafik perbandingan ke folder `benchmark_outputs/` sebagai bahan penulisan artikel jurnal ilmiah (*Generation Journal Vol. 10 No. 1*).

---

## 2. Existing Repository Architecture (Baseline)
- **Dataset:** `datasets/indonesian_news_clean.csv`
  - Kolom utama: `title` (judul), `content` / isi berita, `url` (tautan), `tag`, `source`, `date`.
- **Static Embedding Baseline:** `datasets/glove_50dim_wiki.id.case.text.txt` (370.013 kata, 50 dimensi).
  - Pembobotan struktur berita: Judul (65%), Konten (25%), Tag (10%).
  - Skor Hybrid: $S_{hybrid} = 0.65 \cdot G' + 0.35 \cdot T'$ (Min-Max Normalized).
- **UI Framework:** Streamlit (`app_optimized.py` atau `app.py`).

---

## 3. Target Architecture & New Modules

### A. Directory Structure Update
Pertahankan file lama, dan tambahkan struktur modular berikut:
```text
Semantic-News-Search-Engine-GloVe-/
├── datasets/
│   ├── indonesian_news_clean.csv
│   ├── glove_50dim_wiki.id.case.text.txt
│   └── indobert_doc_embeddings.npy       # Cache vektor dokumen IndoBERT (768d)
├── engines/
│   ├── __init__.py
│   ├── glove_engine.py                   # Ekstraksi/wrap logika GloVe + TF-IDF lama
│   └── indobert_engine.py                # Modul baru IndoBERT Contextual Embedding
├── evaluate_benchmark.py                 # Skrip eksperimen & generator grafik jurnal
├── benchmark_outputs/                    # Output tabel CSV & chart PNG resolusi tinggi (300 DPI)
├── app_optimized.py                      # UI Streamlit diperbarui (Tab Search + Tab Komparasi)
├── requirements.txt                      # Tambahkan torch, transformers, matplotlib, seaborn
└── design.md                             # Dokumen spesifikasi ini