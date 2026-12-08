# Topic Modelling Komentar YouTube tentang GTA VI Setelah Perilisan

Final Project mata kuliah **Text Mining**, S1 Sains Data, Institut Teknologi Sepuluh Nopember.
Kategori: **Text Clustering / Topic Modelling**.

Project ini mengelompokkan komentar YouTube tentang *Grand Theft Auto VI* yang ditulis setelah game
dirilis (19 November 2026) untuk menemukan topik yang dibicarakan penonton, lalu melihat topik mana yang
paling disetujui penonton berdasarkan jumlah like. Komentar berbahasa Inggris dan Indonesia dianalisis
secara terpisah.

## Anggota dan pembagian tugas

| Nama | NRP | Tahapan | Skenario pengujian |
| --- | --- | --- | --- |
|  |  | Pengumpulan data (scraping) dan preprocessing | S1: variasi preprocessing (lengkap vs tanpa stemming vs filter >= 5 kata vs tanpa normalisasi slang) |
|  |  | Representasi teks / ekstraksi fitur | S2: BoW vs TF-IDF vs sentence embeddings |
|  |  | Pemodelan clustering dan topic modelling | S3: K-Means (TF-IDF), K-Means (embeddings), LDA, BERTopic |
|  |  | Evaluasi, analisis hasil, dan prototipe Streamlit | S4: variasi jumlah cluster k = 3 sampai 15 |

## Struktur folder

```
├── app/streamlit_app.py           # prototipe Streamlit
├── data/
│   ├── resources/                 # kamus slang + stopword Indonesia
│   ├── video_list.csv             # daftar video sumber (dibuat di notebook 01)
│   ├── raw/                       # hasil scraping mentah + log scraping
│   └── processed/                 # hasil preprocessing per bahasa
├── models/<en|id>/                # model final + word cloud (dibuat notebook 04)
├── notebooks/
│   ├── 01_scraping.ipynb
│   ├── 02_preprocessing_eda.ipynb
│   ├── 03_skenario_pengujian.ipynb
│   └── 04_model_final_analisis.ipynb
├── results/                       # tabel dan grafik skenario untuk laporan
├── scripts/                       # script scraping dan preprocessing (CLI)
└── src/                           # preprocessing.py, modeling.py, scenarios.py
```

## Cara menjalankan

### 1. Instalasi

```bash
pip install -r requirements.txt
```

Di Google Colab: upload/clone repository, `%cd` ke foldernya, lalu jalankan perintah yang sama.
Untuk notebook 03 dan 04 gunakan runtime GPU (Runtime > Change runtime type > T4 GPU) agar
perhitungan sentence embeddings cepat.

### 2. API key YouTube

1. Buka Google Cloud Console, buat project, aktifkan **YouTube Data API v3**.
2. Buat API key (APIs & Services > Credentials > Create credentials > API key).
3. Salin `.env.example` menjadi `.env`, lalu isi `YT_API_KEY=...`.

### 3. Urutan pengerjaan

| Langkah | Notebook / perintah | Hasil |
| --- | --- | --- |
| 1. Cari video | `python scripts/find_videos.py` | `data/video_candidates.csv` |
| 2. Pilih video (manual) | edit lalu simpan sebagai `data/video_list.csv` | daftar video final |
| 3. Scraping | `python scripts/scrape_comments.py` | `data/raw/comments_raw.csv` |
| 4. Preprocessing + EDA | `notebooks/02_preprocessing_eda.ipynb` | `data/processed/comments_en.csv`, `comments_id.csv` |
| 5. Skenario pengujian | `notebooks/03_skenario_pengujian.ipynb` (jalankan untuk `en` dan `id`) | `results/` |
| 6. Model final | `notebooks/04_model_final_analisis.ipynb` (untuk `en` dan `id`) | `models/en`, `models/id` |
| 7. Aplikasi | `streamlit run app/streamlit_app.py` | prototipe |

Langkah 1-3 juga bisa dijalankan dari `notebooks/01_scraping.ipynb`.

## Dataset

- **Sumber:** komentar utama (top-level) video YouTube tentang GTA VI, diambil dengan YouTube Data API v3.
- **Kriteria:** video diunggah dan komentar ditulis pada/setelah 19 November 2026.
- **Periode scraping:** (isi tanggal, lihat `data/raw/scrape_log.csv`).
- **Jumlah data:** (isi dari `data/processed/preprocessing_stats.csv`).
- **Etika:** nama/username komentator tidak disimpan; hanya teks, tanggal, dan jumlah like.

## Atribusi

- Kamus slang Indonesia: N. A. Salsabila, Y. A. Winatmoko, A. A. Septiandri, A. Jamal (2018),
  *Colloquial Indonesian Lexicon*, https://github.com/nasalsabila/kamus-alay
- Stopword Indonesia: https://github.com/stopwords-iso/stopwords-id dan daftar stopword Sastrawi
- Stemming Indonesia: Sastrawi (https://github.com/har07/PySastrawi)
- Lemmatization Inggris: simplemma (https://github.com/adbar/simplemma)
- Topic modelling: BERTopic (M. Grootendorst, 2022), https://github.com/MaartenGr/BERTopic
- Sentence embeddings: `paraphrase-multilingual-MiniLM-L12-v2` (sentence-transformers)
