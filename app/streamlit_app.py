"""GTA VI Topic Explorer - aplikasi Streamlit untuk eksplorasi topic modelling.

Jalankan dari folder utama proyek:
    streamlit run app/streamlit_app.py

Revisi ini hanya menyusun ulang antarmuka. Model, preprocessing, prediksi,
parameter, data, visualisasi, dan hasil eksperimen tetap menggunakan artefak
serta fungsi dari proyek asli.
"""
import glob
import html
import os
import re
import sys

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.modeling import load_meta  # noqa: E402
from src.preprocessing import (EN_STOPWORDS, ID_STOPWORDS, SLANG_ID,  # noqa: E402
                               detect_language, preprocess_new_text)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from interpretasi import INTERPRETASI, PERBANDINGAN  # noqa: E402

LANG_NAMES = {"en": "Inggris", "id": "Indonesia"}
PAGE_NAMES = ["Dashboard", "Input & Prediksi", "Eksplorasi Topik", "Evaluasi Model", "Tentang"]
SCENARIO_TITLES = {
    "s1": "Variasi Preprocessing",
    "s2": "Ekstraksi Fitur",
    "s3": "Algoritma",
    "s4": "Jumlah Cluster",
}

# Palet warna (diambil dari gambar referensi: langit sunset pink-oranye-ungu + aksen teal).
GTA_PRIMARY = "#E8629C"   # pink utama
GTA_ACCENT = "#FBB381"    # peach sunset
GTA_MUTED = "#C9B6E4"     # lavender
GTA_COLORS = [            # kategori / cluster pada grafik
    "#E8629C", "#4CC9B0", "#FBB381", "#9B6BE0", "#F48588", "#7FB3D5",
    "#BC60A2", "#FFD98A", "#6FE3C8", "#C9B6E4", "#F7A8C8", "#8A7CF0",
]
BACKGROUND_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "background.jpg")

st.set_page_config(page_title="GTA VI Topic Explorer", page_icon="🎮", layout="wide")


# ---------------------------------------------------------------------------
# Proporsi layout utama (sidebar dan konten saja)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Desktop: sidebar terkendali, konten utama memakai sisa ruang. */
    @media (min-width: 1200px) {
        section[data-testid="stSidebar"] {
            box-sizing: border-box !important;
            width: clamp(300px, 18.8vw, 340px) !important;
            min-width: clamp(300px, 18.8vw, 340px) !important;
            max-width: 340px !important;
            flex: 0 0 clamp(300px, 18.8vw, 340px) !important;
        }
        section[data-testid="stSidebar"] > div,
        [data-testid="stSidebarContent"] {
            width: 100% !important;
            min-width: 0 !important;
            box-sizing: border-box !important;
        }
        [data-testid="stMainBlockContainer"],
        section.main > div.block-container {
            box-sizing: border-box !important;
            width: min(calc(100% - 3rem), 1200px) !important;
            max-width: 1200px !important;
            margin-left: auto !important;
            margin-right: auto !important;
        }
    }

    /* Layar menengah: sidebar mengikuti lebar viewport dengan batas aman. */
    @media (min-width: 769px) and (max-width: 1199px) {
        section[data-testid="stSidebar"] {
            box-sizing: border-box !important;
            width: clamp(260px, 24vw, 310px) !important;
            min-width: clamp(260px, 24vw, 310px) !important;
            max-width: 310px !important;
            flex: 0 0 clamp(260px, 24vw, 310px) !important;
        }
        section[data-testid="stSidebar"] > div,
        [data-testid="stSidebarContent"] {
            width: 100% !important;
            min-width: 0 !important;
            box-sizing: border-box !important;
        }
        [data-testid="stMainBlockContainer"],
        section.main > div.block-container {
            box-sizing: border-box !important;
            width: calc(100% - 2rem) !important;
            max-width: 100% !important;
            margin-left: auto !important;
            margin-right: auto !important;
        }
    }

    /* Layar kecil: biarkan mekanisme collapse/drawer bawaan Streamlit bekerja. */
    @media (max-width: 768px) {
        section[data-testid="stSidebar"] {
            width: min(84vw, 20rem) !important;
            min-width: min(84vw, 20rem) !important;
            max-width: min(84vw, 20rem) !important;
        }
        [data-testid="stMainBlockContainer"],
        section.main > div.block-container {
            box-sizing: border-box !important;
            width: 100% !important;
            max-width: 100% !important;
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def _background_data_uri():
    """Gambar latar dibaca sekali dan disisipkan sebagai data URI agar tidak butuh static serving."""
    try:
        import base64
        with open(BACKGROUND_FILE, "rb") as handle:
            return "data:image/jpeg;base64," + base64.b64encode(handle.read()).decode("ascii")
    except OSError:
        return ""


_THEME_CSS = """
<style>
:root{
  --gta-bg:#150F2E; --gta-panel-solid:#1B1340; --gta-border:rgba(206,168,238,.34);
  --gta-text:#F6EEFF; --gta-muted:#C9B8E6; --gta-pink:#E8629C; --gta-peach:#FBB381;
}
html,body{background:#150F2E}
.stApp{__APP_BACKGROUND__ background-color:var(--gta-bg) !important; color:var(--gta-text)}
[data-testid="stHeader"]{background:transparent !important}
[data-testid="stAppViewContainer"],[data-testid="stMain"],section.main{background:transparent !important}

/* Sidebar */
[data-testid="stSidebar"]{background:linear-gradient(180deg,rgba(27,19,64,.93),rgba(21,14,46,.96)) !important;
  border-right:1px solid rgba(206,168,238,.22);backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px)}
[data-testid="stSidebarContent"],[data-testid="stSidebar"] > div:first-child{background:transparent !important}

/* Teks */
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp h5,.stApp h6{color:var(--gta-text)}
[data-testid="stCaptionContainer"],[data-testid="stMetricLabel"]{color:var(--gta-muted)}
.stApp a{color:#F7A8C8}
.stApp a:hover{color:var(--gta-peach)}
.stApp code{color:var(--gta-peach);background:rgba(155,107,224,.20)}
[data-testid="stCode"] pre,.stCodeBlock pre{background:rgba(16,11,38,.88) !important}
.stApp hr{border-color:rgba(206,168,238,.26) !important}

/* Container, expander, gambar, grafik */
[data-testid="stVerticalBlockBorderWrapper"]{border-color:rgba(206,168,238,.34) !important}
[data-testid="stExpander"] details{background:rgba(24,17,52,.66);border:1px solid rgba(206,168,238,.32);border-radius:12px}
[data-testid="stExpander"] summary:hover{color:var(--gta-pink)}
[data-testid="stImage"] img{border-radius:10px;border:1px solid rgba(206,168,238,.30)}
[data-testid="stVegaLiteChart"],[data-testid="stArrowVegaLiteChart"]{border:1px solid rgba(206,168,238,.28);border-radius:12px;overflow:hidden}
[data-testid="stDataFrame"]{border:1px solid rgba(206,168,238,.28);border-radius:10px;overflow:hidden}

/* Tombol */
.stButton > button,.stDownloadButton > button,[data-testid="stFormSubmitButton"] > button,
button[data-testid="stBaseButton-secondary"]{background:rgba(42,29,90,.78);border:1px solid rgba(206,168,238,.42);color:var(--gta-text)}
.stButton > button:hover,.stDownloadButton > button:hover,button[data-testid="stBaseButton-secondary"]:hover{
  border-color:var(--gta-pink);color:#fff;background:rgba(232,98,156,.20)}
.stButton > button[kind="primary"],.stDownloadButton > button[kind="primary"],button[data-testid="stBaseButton-primary"]{
  background:linear-gradient(90deg,#E8629C,#BC60A2);border:1px solid rgba(255,255,255,.18);color:#fff}
.stButton > button[kind="primary"]:hover,button[data-testid="stBaseButton-primary"]:hover{filter:brightness(1.08);border-color:rgba(255,255,255,.35)}

/* Input, textarea, select, number, file uploader */
[data-baseweb="input"],[data-baseweb="textarea"],[data-baseweb="select"] > div{
  background-color:rgba(18,12,40,.82) !important;border-color:rgba(206,168,238,.38) !important}
[data-baseweb="base-input"],[data-baseweb="textarea"] textarea,[data-baseweb="base-input"] input{background:transparent !important;color:var(--gta-text) !important}
[data-baseweb="input"]:focus-within,[data-baseweb="textarea"]:focus-within,[data-baseweb="select"] > div:focus-within{
  border-color:var(--gta-pink) !important;box-shadow:0 0 0 1px var(--gta-pink) !important}
[data-baseweb="popover"] ul,[data-baseweb="menu"]{background:var(--gta-panel-solid) !important}
[data-baseweb="popover"] li:hover,[data-baseweb="menu"] li:hover,[data-baseweb="popover"] li[aria-selected="true"]{background:rgba(232,98,156,.24) !important}
[data-testid="stFileUploaderDropzone"]{background:rgba(18,12,40,.74);border:1px dashed rgba(206,168,238,.55)}

/* Tab (jika dipakai) */
button[data-baseweb="tab"][aria-selected="true"]{color:var(--gta-pink)}
[data-baseweb="tab-highlight"]{background-color:var(--gta-pink) !important}

/* Notifikasi: semua nada memakai warna palet */
[data-testid="stAlert"] [data-baseweb="notification"]{background:rgba(114,72,172,.26) !important;border:1px solid rgba(206,168,238,.38);border-radius:12px;color:var(--gta-text)}
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) [data-baseweb="notification"]{background:rgba(76,201,176,.16) !important;border-color:rgba(76,201,176,.55)}
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) [data-baseweb="notification"]{background:rgba(251,179,129,.16) !important;border-color:rgba(251,179,129,.60)}
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) [data-baseweb="notification"]{background:rgba(232,98,156,.20) !important;border-color:rgba(232,98,156,.62)}

/* Halaman Tentang */
.st-key-gta_about h3{font-size:1.4rem;font-weight:700;margin:1.5rem 0 .55rem;padding-bottom:.3rem;border-bottom:1px solid rgba(206,168,238,.28)}
.st-key-gta_about p{line-height:1.65;margin-bottom:.6rem}
.st-key-gta_about ul{margin:.1rem 0 .9rem;padding-left:1.3rem}
.st-key-gta_about li{line-height:1.6;margin-bottom:.2rem}
.st-key-gta_about p strong{color:#FFE3EF}
</style>
"""
_background_uri = _background_data_uri()
_app_background = (
    "background:linear-gradient(180deg,rgba(21,15,46,.64) 0%,rgba(21,15,46,.80) 50%,rgba(21,15,46,.90) 100%),"
    f"url('{_background_uri}') center center / cover no-repeat fixed !important;"
    if _background_uri else
    "background:linear-gradient(180deg,#2A1D5A 0%,#150F2E 100%) fixed !important;"
)
st.markdown(_THEME_CSS.replace("__APP_BACKGROUND__", _app_background), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Memuat metadata, dataset, dan model (tetap menggunakan cache)
# ---------------------------------------------------------------------------
def available_langs():
    return [lang for lang in ("en", "id")
            if os.path.exists(os.path.join(ROOT, "models", lang, "meta.json"))]


@st.cache_resource(show_spinner="Memuat metadata dan dataset...")
def load_dataset(lang):
    """Memuat metadata dan dokumen tanpa memaksa model embedding ikut dimuat."""
    model_dir = os.path.join(ROOT, "models", lang)
    meta = load_meta(model_dir)
    docs = pd.read_csv(os.path.join(model_dir, "docs_clusters.csv"))
    docs["text_clean"] = docs["text_clean"].fillna("")
    return {"meta": meta, "docs": docs, "dir": model_dir}


@st.cache_resource(show_spinner="Memuat model...")
def load_bundle(lang):
    """Memuat model final dan indeks pencarian komentar untuk satu bahasa."""
    dataset = load_dataset(lang)
    meta, docs, model_dir = dataset["meta"], dataset["docs"], dataset["dir"]
    bundle = {"meta": meta, "docs": docs, "dir": model_dir, "model": None, "vectorizer": None}
    if meta["method"] == "bertopic":
        from bertopic import BERTopic

        bundle["model"] = BERTopic.load(
            os.path.join(model_dir, "bertopic"),
            embedding_model=load_encoder(meta["embedding_model"]),
        )
    else:
        bundle["model"] = joblib.load(os.path.join(model_dir, "model.joblib"))
    vectorizer_path = os.path.join(model_dir, "vectorizer.joblib")
    if os.path.exists(vectorizer_path):
        bundle["vectorizer"] = joblib.load(vectorizer_path)
    search_vec = TfidfVectorizer(min_df=2, ngram_range=(1, 2))
    bundle["search_vec"] = search_vec
    bundle["search_X"] = search_vec.fit_transform(docs["text_clean"])
    return bundle


@st.cache_resource(show_spinner="Memuat model embedding (sekali saja)...")
def load_encoder(name):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def embed(bundle, texts_light):
    meta = bundle["meta"]
    if meta["method"] != "bertopic" and meta["representation"] != "embedding":
        return None
    return np.asarray(load_encoder(meta["embedding_model"]).encode(
        list(texts_light), normalize_embeddings=True, batch_size=64))


def predict(bundle, texts_light, texts_clean, emb=None):
    """Mengembalikan label cluster sesuai implementasi model final proyek."""
    meta, model, vec = bundle["meta"], bundle["model"], bundle["vectorizer"]
    method, rep = meta["method"], meta["representation"]
    if method == "bertopic":
        emb = embed(bundle, texts_light) if emb is None else emb
        topics, _ = model.transform(list(texts_clean), emb)
        return np.asarray(topics)
    if rep == "embedding":
        emb = embed(bundle, texts_light) if emb is None else emb
        return model.predict(emb)
    X = vec.transform(texts_clean)
    if method == "lda":
        return model.transform(X).argmax(axis=1)
    return model.predict(X)


def cluster_name(meta, cluster):
    if int(cluster) == -1:
        return "Outlier / tidak masuk topik mana pun"
    return meta["cluster_names"].get(str(int(cluster)), f"Cluster {cluster}")


def guess_language(text):
    """Deteksi bahasa yang sudah dipakai aplikasi; None berarti tidak meyakinkan.

    Fungsi detect_language dari pipeline proyek menjadi detektor utama. Aturan
    kata khas yang sebelumnya ada di aplikasi tetap dipertahankan sebagai
    dukungan untuk teks informal. Tidak ada fallback ke bahasa sidebar/model.
    """
    lang = detect_language(text)
    if lang in ("en", "id"):
        return lang
    words = re.findall(r"[a-z]+", str(text).lower())
    id_hits = sum((word in ID_STOPWORDS or word in SLANG_ID) and word not in EN_STOPWORDS
                  for word in words)
    en_hits = sum(word in EN_STOPWORDS and word not in ID_STOPWORDS for word in words)
    if id_hits > en_hits:
        return "id"
    if en_hits > id_hits:
        return "en"
    return None


def topic_scores(bundle, emb):
    """Kemiripan (cosine) embedding teks dengan embedding tiap topik BERTopic. None jika tidak tersedia."""
    model = bundle["model"]
    te = getattr(model, "topic_embeddings_", None)
    if emb is None or te is None:
        return None
    te = np.asarray(te)
    te = te / np.linalg.norm(te, axis=1, keepdims=True)
    sims = te @ (emb / np.linalg.norm(emb))
    offset = getattr(model, "_outliers", 0)
    return {i - offset: float(sv) for i, sv in enumerate(sims) if i - offset != -1}


def confidence_label(pred, scores):
    if not scores:
        return None, None
    ranked = sorted(scores.items(), key=lambda item: -item[1])
    top = ranked[0]
    second = ranked[1] if len(ranked) > 1 else (None, 0.0)
    if pred == top[0] and top[1] - second[1] >= 0.05 and top[1] >= 0.3:
        return "tinggi", ranked
    if pred == top[0] or (pred in scores and top[1] - scores[pred] < 0.03):
        return "sedang", ranked
    return "rendah", ranked


def similar_comments(bundle, text_clean, cluster, n=3, min_sim=0.08):
    """Komentar paling mirip (TF-IDF) di topik yang sama."""
    docs = bundle["docs"]
    query = bundle["search_vec"].transform([text_clean])
    similarities = cosine_similarity(query, bundle["search_X"]).ravel()
    mask = (docs["cluster"].values == cluster) & (similarities >= min_sim)
    indices = np.where(mask)[0]
    indices = indices[np.argsort(-similarities[indices])][:n]
    result = docs.iloc[indices][["text", "like_count"]].copy()
    result.insert(1, "kemiripan", np.round(similarities[indices], 2))
    return result


# ---------------------------------------------------------------------------
# Komponen tampilan bersama
# ---------------------------------------------------------------------------
def render_metric_cards(meta, docs):
    evaluation = meta.get("evaluation") or {}
    metric_specs = [
        ("silhouette", "Silhouette"),
        ("davies_bouldin", "Davies-Bouldin"),
        ("coherence_cv", "Coherence c_v"),
        ("topic_diversity", "Topic diversity"),
    ]
    cols = st.columns(4)
    for col, (key, label) in zip(cols, metric_specs):
        value = evaluation.get(key)
        if value is not None:
            col.metric(label, f"{value:.3f}")
        else:
            col.metric(label, "Belum tersedia")


def _inline_markdown_to_html(value):
    """Mengubah penekanan Markdown sederhana menjadi HTML aman untuk kartu."""
    text = html.escape(str(value))
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", text)
    return text.replace("\n", "<br>")


def render_interpretation(lang, key, heading=None, card_grid=False):
    items = INTERPRETASI.get(lang, {}).get(key, [])
    if not items:
        st.info("Interpretasi untuk bagian ini belum tersedia.")
        return

    if card_grid:
        heading_text = heading or "Ringkasan temuan"
        cards = []
        for label, description in items:
            is_decision = "keputusan" in label.strip().casefold()
            card_class = "evaluation-card evaluation-card--decision" if is_decision else "evaluation-card"
            body_class = "evaluation-card-body evaluation-decision-body" if is_decision else "evaluation-card-body"
            cards.append(
                f"<section class='{card_class}'>"
                f"<div class='evaluation-card-title'>{_inline_markdown_to_html(label)}</div>"
                "<div class='evaluation-card-divider'></div>"
                f"<div class='{body_class}'><ul><li>{_inline_markdown_to_html(description)}</li></ul></div>"
                "</section>"
            )
        st.markdown(
            """
            <style>
            .evaluation-summary-heading{font-size:17px;font-weight:700;line-height:1.3;margin:6px 0 10px;color:inherit}
            .evaluation-summary-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px 12px;width:100%;align-items:stretch}
            .evaluation-card{box-sizing:border-box;min-width:0;min-height:0;border:1px solid rgba(206,168,238,.38);border-radius:10px;background:rgba(24,17,52,.74);padding:11px 14px;color:inherit}
            .evaluation-card-title{font-size:15px;font-weight:700;line-height:1.3;margin:0;color:inherit;overflow-wrap:anywhere}
            .evaluation-card-divider{height:1px;background:rgba(206,168,238,.38);margin:7px 0 8px}
            .evaluation-card-body{font-size:13.5px;font-weight:400;line-height:1.5;color:inherit;overflow-wrap:anywhere}
            .evaluation-card-body ul{padding-left:1rem;margin:0}
            .evaluation-card-body li{padding-left:2px;margin:0 0 4px}
            .evaluation-card-body li:last-child{margin-bottom:0}
            .evaluation-card--decision{background:rgba(46,31,96,.78);border-color:rgba(232,98,156,.60)}
            .evaluation-decision-body{border:1px solid rgba(206,168,238,.34);border-radius:7px;background:rgba(46,31,96,.78);padding:8px 10px}
            @media(max-width:850px){.evaluation-summary-grid{grid-template-columns:1fr}}
            </style>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div class='evaluation-summary-heading'>{html.escape(heading_text)}</div>"
            f"<div class='evaluation-summary-grid'>{''.join(cards)}</div>",
            unsafe_allow_html=True,
        )
        return

    if heading:
        st.markdown(f"**{heading}**")
    for label, description in items:
        with st.container(border=True):
            st.markdown(f"**{label}**")
            st.markdown(description)


def topic_matches(meta, cluster_id, query):
    if not query:
        return True
    name = cluster_name(meta, cluster_id)
    keywords = " ".join(meta.get("top_words", {}).get(str(cluster_id), []))
    return query.casefold() in f"{name} {keywords}".casefold()


def render_combined_topic_distribution(datasets):
    """Render satu distribusi gabungan yang mencakup topik kedua bahasa."""
    distribution_rows = []
    for lang in ("en", "id"):
        if lang not in datasets:
            continue
        dataset = datasets[lang]
        meta, docs = dataset["meta"], dataset["docs"]
        valid_docs = docs.loc[docs["cluster"] != -1, "cluster"]
        counts = valid_docs.value_counts()
        for cluster_id, count in counts.items():
            topic_label = cluster_name(meta, int(cluster_id))
            distribution_rows.append({
                "topik": f"{topic_label} ({LANG_NAMES[lang]})",
                "jumlah": int(count),
            })

    st.subheader("Distribusi jumlah komentar tiap topik")
    if not distribution_rows:
        st.info("Distribusi topik belum tersedia untuk kedua model.")
        return

    sizes = pd.DataFrame(distribution_rows)
    st.altair_chart(alt.Chart(sizes).mark_bar(color=GTA_PRIMARY).encode(
        x="jumlah:Q", y=alt.Y("topik:N", sort="-x"),
        tooltip=["topik", "jumlah"]), width="stretch")


def render_topic_visualizations(dataset, search_query=""):
    """Visualisasi lama ditampilkan dengan data dan encoding yang dipertahankan."""
    meta, docs, model_dir = dataset["meta"], dataset["docs"], dataset["dir"]
    data = docs.copy()
    data["topik"] = data["cluster"].apply(lambda c: cluster_name(meta, c))
    valid = data[data["cluster"] != -1]

    st.subheader("Rasio likes terhadap komentar")
    likes = pd.DataFrame(meta.get("likes", []))
    if not likes.empty:
        likes["topik"] = likes["cluster"].apply(lambda c: cluster_name(meta, c))
        st.caption("Rasio = bagian likes / bagian jumlah komentar. Rasio > 1 berarti topik mendapat bagian likes "
                   "lebih besar daripada bagian komentarnya (lebih disetujui penonton).")
        rule = alt.Chart(pd.DataFrame({"x": [1]})).mark_rule(
            strokeDash=[4, 4], color=GTA_MUTED).encode(x="x:Q")
        bars = alt.Chart(likes).mark_bar(color=GTA_ACCENT).encode(
            x=alt.X("rasio_likes_vs_komentar:Q", title="rasio likes vs komentar"),
            y=alt.Y("topik:N", sort="-x"),
            tooltip=["topik", "jumlah_komentar",
                     alt.Tooltip("rasio_likes_vs_komentar:Q", format=".2f")])
        st.altair_chart(bars + rule, width="stretch")
        columns = [column for column in [
            "topik", "jumlah_komentar", "pct_komentar", "pct_likes",
            "rasio_likes_vs_komentar", "pct_disukai", "pct_likes_10plus", "mean_likes"
        ] if column in likes.columns]
        st.dataframe(likes[columns].round(2), width="stretch", hide_index=True)
    else:
        st.info("Data rasio likes belum tersedia untuk model ini.")

    st.subheader("Peta topik 2D")
    if len(data):
        sample = data.sample(min(len(data), 5000), random_state=1)
        sample["teks"] = sample["text"].astype(str).str.slice(0, 120)
        st.altair_chart(alt.Chart(sample).mark_circle(size=12, opacity=0.6).encode(
            x=alt.X("x:Q", axis=None), y=alt.Y("y:Q", axis=None),
            color=alt.Color("topik:N", scale=alt.Scale(range=GTA_COLORS)),
            tooltip=["topik", "teks", "like_count"]).interactive(), width="stretch")
    else:
        st.info("Data untuk peta topik belum tersedia.")

    if "video_type" in data and data["video_type"].notna().any():
        st.subheader("Komposisi topik berdasarkan jenis video (%)")
        composition = pd.crosstab(valid["topik"], valid["video_type"], normalize="columns") * 100
        st.dataframe(composition.round(1), width="stretch")

    st.subheader("Kata kunci, word cloud, dan komentar representatif")
    topic_ids = sorted(meta.get("top_words", {}).keys(), key=int)
    matched = [cluster_id for cluster_id in topic_ids
               if topic_matches(meta, cluster_id, search_query)]
    if search_query and not matched:
        st.info("Tidak ditemukan topik yang cocok dengan nama atau kata kunci pencarian.")
    for cluster_id in matched:
        cluster_number = int(cluster_id)
        count = int((data["cluster"] == cluster_number).sum())
        with st.expander(f"{cluster_name(meta, cluster_number)} ({count:,} komentar)"):
            left, right = st.columns([1, 1])
            with left:
                st.markdown("**Kata kunci:** " + ", ".join(meta["top_words"].get(cluster_id, [])))
                st.markdown("**Contoh komentar:**")
                examples = meta.get("representative_docs", {}).get(cluster_id, [])[:5]
                if examples:
                    for example in examples:
                        st.markdown(f"- {str(example)[:200]}")
                else:
                    st.caption("Contoh komentar representatif belum tersedia.")
            with right:
                wordcloud_path = os.path.join(model_dir, "wordclouds", f"{cluster_id}.png")
                if os.path.exists(wordcloud_path):
                    st.image(wordcloud_path)
                else:
                    st.caption("Word cloud untuk topik ini belum tersedia.")


def render_evaluation_for_language(lang, dataset):
    meta = dataset["meta"]
    st.markdown(f"### Model bahasa {LANG_NAMES[lang]}")
    st.subheader("Evaluasi model final")
    render_metric_cards(meta, dataset["docs"])

    st.subheader("Hasil Pengujian")
    found = False
    for key in ("s1", "s2", "s3", "s4"):
        csv_files = sorted(glob.glob(os.path.join(ROOT, "results", f"{key}_*_{lang}.csv")))
        figure_files = sorted(glob.glob(os.path.join(ROOT, "results", "figures", f"{key}_*_{lang}.png")))
        if not csv_files and not figure_files:
            continue
        found = True
        with st.container(border=True):
            st.markdown(f"#### {SCENARIO_TITLES[key]}")
            for csv_path in csv_files:
                st.dataframe(pd.read_csv(csv_path).round(3), width="stretch", hide_index=True)
            for figure_path in figure_files:
                st.image(figure_path)
            render_interpretation(lang, key, "Ringkasan temuan", card_grid=True)
    if not found:
        st.info("Belum ada hasil skenario. Jalankan notebook 03 untuk bahasa ini.")



# ---------------------------------------------------------------------------
# Halaman Dashboard
# ---------------------------------------------------------------------------
def render_dashboard(datasets):
    st.title("GTA VI Topic Explorer")
    st.caption("Eksplorasi topik komentar YouTube GTA VI melalui model bahasa Inggris dan Indonesia.")

    total_comments = sum(len(dataset["docs"]) for dataset in datasets.values())
    english_count = len(datasets["en"]["docs"]) if "en" in datasets else 0
    indonesian_count = len(datasets["id"]["docs"]) if "id" in datasets else 0
    total_topics = sum(len(dataset["meta"].get("top_words", {})) for dataset in datasets.values())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total komentar", f"{total_comments:,}")
    c2.metric("Komentar bahasa Inggris", f"{english_count:,}")
    c3.metric("Komentar bahasa Indonesia", f"{indonesian_count:,}")
    c4.metric("Total topik kedua model", f"{total_topics:,}")

    st.subheader("Insight utama")
    ordered_languages = [lang for lang in ("en", "id") if lang in datasets]
    cols = st.columns(max(len(ordered_languages), 1))
    for col, lang in zip(cols, ordered_languages):
        if lang not in datasets:
            continue
        dataset = datasets[lang]
        meta, docs = dataset["meta"], dataset["docs"]
        counts = docs.loc[docs["cluster"] != -1, "cluster"].value_counts()
        with col:
            with st.container(border=True):
                st.markdown(f"**Model bahasa {LANG_NAMES[lang]}**")
                st.metric("Jumlah topik", len(meta.get("top_words", {})))
                if len(counts):
                    top_cluster = int(counts.index[0])
                    top_count = int(counts.iloc[0])
                    pct = top_count / max(len(docs), 1) * 100
                    st.markdown("**Topik paling banyak dibicarakan**")
                    st.write(cluster_name(meta, top_cluster))
                    st.caption(f"{top_count:,} komentar ({pct:.1f}% dari seluruh komentar model ini)")
                else:
                    st.info("Distribusi topik belum tersedia.")
                st.markdown("**Karakteristik komentar**")
                characteristics = INTERPRETASI.get(lang, {}).get("final", [])
                if len(characteristics) > 1:
                    st.markdown(characteristics[1][1])
                else:
                    st.caption("Ringkasan karakteristik belum tersedia.")

    st.caption("Insight dihitung dari dokumen dan metadata model yang tersimpan. Deteksi bahasa untuk input baru "
               "dilakukan otomatis; halaman ini tidak mengubah model maupun hasil clustering.")


# ---------------------------------------------------------------------------
# Halaman Input & Prediksi
# ---------------------------------------------------------------------------
def render_single_text_result(text, detected_lang):
    light_text, clean_text = preprocess_new_text(text, detected_lang)
    if not clean_text.strip():
        st.error("Setelah preprocessing, tidak ada kata bermakna yang tersisa. Coba komentar yang lebih jelas atau lebih panjang.")
        return

    try:
        bundle = load_bundle(detected_lang)
        meta = bundle["meta"]
        embeddings = embed(bundle, [light_text])
        cluster = int(predict(bundle, [light_text], [clean_text], emb=embeddings)[0])
    except Exception as error:  # mis. model embedding gagal dimuat
        st.error(f"Gagal memprediksi: {error}")
        return

    scores = topic_scores(bundle, embeddings[0] if embeddings is not None else None)
    confidence, ranked = confidence_label(cluster, scores)
    st.success(f"Bahasa terdeteksi: {LANG_NAMES[detected_lang]}")
    st.subheader(f"Topik: {cluster_name(meta, cluster)}")

    if confidence:
        messages = {
            "tinggi": "Keyakinan **tinggi**: komentar jelas paling dekat dengan topik ini.",
            "sedang": "Keyakinan **sedang**: komentar juga cukup dekat dengan topik lain (lihat di bawah).",
            "rendah": "Keyakinan **rendah**: komentar ini tidak jelas masuk topik mana. Biasanya karena terlalu pendek atau membahas hal di luar topik-topik yang ada.",
        }
        (st.success if confidence == "tinggi" else st.warning)(messages[confidence])
    if len(clean_text.split()) <= 2:
        st.caption("Komentar sangat pendek setelah preprocessing, jadi prediksinya kurang andal.")

    left, right = st.columns([1, 1])
    with left:
        st.markdown("**Teks setelah preprocessing**")
        st.code(clean_text)
        if cluster != -1:
            st.markdown("**Kata kunci topik**")
            st.write(", ".join(meta.get("top_words", {}).get(str(cluster), [])))
            like_row = next((row for row in meta.get("likes", []) if row["cluster"] == cluster), None)
            if like_row and "rasio_likes_vs_komentar" in like_row:
                st.metric("Rasio likes topik ini (> 1 = lebih disetujui)",
                          f"{like_row['rasio_likes_vs_komentar']:.2f}")
        if ranked:
            st.markdown("**Kemiripan dengan 3 topik terdekat**")
            top_three = pd.DataFrame([
                {"topik": cluster_name(meta, topic), "kemiripan": round(value, 3)}
                for topic, value in ranked[:3]
            ])
            st.dataframe(top_three, width="stretch", hide_index=True)
    with right:
        wordcloud_path = os.path.join(bundle["dir"], "wordclouds", f"{cluster}.png")
        if os.path.exists(wordcloud_path):
            st.image(wordcloud_path, caption="Word cloud topik")
        else:
            st.caption("Word cloud untuk hasil ini belum tersedia.")

    similar = similar_comments(bundle, clean_text, cluster)
    if len(similar):
        st.markdown("**Komentar yang paling mirip di topik ini**")
        st.dataframe(similar, width="stretch", hide_index=True)
    else:
        st.markdown("**Contoh komentar di topik ini**")
        st.caption("Tidak ada komentar yang kata-katanya cukup mirip, jadi ditampilkan contoh komentar yang paling mewakili topik.")
        examples = meta.get("representative_docs", {}).get(str(cluster), [])[:3]
        if examples:
            for example in examples:
                st.markdown(f"- {str(example)[:200]}")
        else:
            st.caption("Contoh komentar representatif belum tersedia.")


def process_uploaded_data(data, text_column, row_limit):
    """Prediksi CSV per komentar dengan deteksi bahasa otomatis tanpa fallback."""
    result = data.head(int(row_limit)).copy().reset_index(drop=True)
    texts = result[text_column].fillna("").astype(str).tolist()
    detected = [guess_language(text) if text.strip() else None for text in texts]

    detected_names = [LANG_NAMES.get(lang, "Tidak terdeteksi") for lang in detected]
    topic_ids = [pd.NA] * len(texts)
    topic_names = [None] * len(texts)
    statuses = ["Menunggu pemrosesan"] * len(texts)
    for index, text in enumerate(texts):
        if not text.strip():
            statuses[index] = "Teks kosong"
        elif detected[index] not in ("en", "id"):
            statuses[index] = "Bahasa tidak terdeteksi"
        elif detected[index] not in available_langs():
            statuses[index] = f"Model bahasa {LANG_NAMES[detected[index]]} tidak tersedia"

    progress = st.progress(0.0, text="Menyiapkan prediksi...")
    done = sum(status != "Menunggu pemrosesan" for status in statuses)
    progress.progress(done / max(len(texts), 1), text=f"Terdeteksi / dilewati {done}/{len(texts)} baris")

    for lang in ("en", "id"):
        indices = [index for index, value in enumerate(detected)
                   if value == lang and statuses[index] == "Menunggu pemrosesan"]
        if not indices:
            continue
        try:
            bundle = load_bundle(lang)
        except Exception as error:
            error_message = str(error).replace("\n", " ")[:160]
            for index in indices:
                statuses[index] = f"Model gagal dimuat: {error_message}"
            done += len(indices)
            progress.progress(min(done / max(len(texts), 1), 1.0),
                              text=f"Memproses {done}/{len(texts)} baris...")
            continue
        prepared = {index: preprocess_new_text(texts[index], lang) for index in indices}
        valid_indices = []
        for index in indices:
            if prepared[index][1].strip():
                valid_indices.append(index)
            else:
                statuses[index] = "Teks kosong setelah preprocessing"
                done += 1

        for start in range(0, len(valid_indices), 64):
            chunk = valid_indices[start:start + 64]
            light_texts = [prepared[index][0] for index in chunk]
            clean_texts = [prepared[index][1] for index in chunk]
            try:
                predictions = predict(bundle, light_texts, clean_texts)
                for index, prediction in zip(chunk, predictions):
                    cluster = int(prediction)
                    topic_ids[index] = cluster
                    topic_names[index] = cluster_name(bundle["meta"], cluster)
                    statuses[index] = "Berhasil"
            except Exception as error:
                error_message = str(error).replace("\n", " ")[:160]
                for index in chunk:
                    statuses[index] = f"Gagal diprediksi: {error_message}"
            done += len(chunk)
            progress.progress(min(done / max(len(texts), 1), 1.0),
                              text=f"Memproses {done}/{len(texts)} baris...")

    progress.empty()
    result["bahasa_terdeteksi"] = detected_names
    result["topik_id"] = pd.array(topic_ids, dtype="Int64")
    result["topik"] = topic_names
    result["status_pemrosesan"] = statuses
    return result


def render_upload_summary(result, total_uploaded=None):
    successful = result["status_pemrosesan"].eq("Berhasil")
    selected_total = len(result)
    uploaded_total = int(total_uploaded if total_uploaded is not None else selected_total)
    processed = int(successful.sum())
    failed = selected_total - processed
    language_counts = result["bahasa_terdeteksi"].value_counts()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total komentar dalam CSV", f"{uploaded_total:,}")
    c2.metric("Baris yang diproses", f"{selected_total:,}")
    c3.metric("Berhasil diproses", f"{processed:,}")
    c4.metric("Tidak berhasil diproses", f"{failed:,}")

    st.markdown("**Distribusi bahasa terdeteksi**")
    lang_cols = st.columns(max(len(language_counts), 1))
    for col, (language, count) in zip(lang_cols, language_counts.items()):
        col.metric(language, f"{int(count):,}")

    if processed:
        st.markdown("**Distribusi hasil prediksi per topik**")
        distribution = (result.loc[successful]
                        .groupby(["bahasa_terdeteksi", "topik"], dropna=False)
                        .size().reset_index(name="jumlah"))
        chart = alt.Chart(distribution).mark_bar().encode(
            x="jumlah:Q", y=alt.Y("topik:N", sort="-x"),
            color=alt.Color("bahasa_terdeteksi:N", scale=alt.Scale(range=GTA_COLORS[:2])),
            tooltip=["bahasa_terdeteksi", "topik", "jumlah"])
        st.altair_chart(chart, width="stretch")
    else:
        st.info("Belum ada komentar yang berhasil diprediksi.")

    st.markdown("**Rincian status pemrosesan**")
    status_counts = result["status_pemrosesan"].value_counts().rename_axis("status").reset_index(name="jumlah")
    st.dataframe(status_counts, width="stretch", hide_index=True)
    st.markdown("**Tabel hasil prediksi**")
    st.dataframe(result, width="stretch", hide_index=True)
    st.download_button(
        "Download hasil prediksi (CSV)",
        data=result.to_csv(index=False).encode("utf-8-sig"),
        file_name="hasil_prediksi_topik.csv",
        mime="text/csv",
        type="primary",
    )


def render_input_page():
    st.title("Input & Prediksi")
    st.caption("Masukkan komentar langsung atau unggah CSV. Sistem mendeteksi bahasa setiap komentar secara otomatis.")

    with st.container(border=True):
        st.subheader("A. Input teks")
        text = st.text_area("Tulis komentar YouTube tentang GTA VI", height=120,
                            placeholder="Masukkan satu komentar berbahasa Inggris atau Indonesia...")
        if st.button("Prediksi topik", key="predict_single", type="primary"):
            if not text.strip():
                st.warning("Masukkan komentar terlebih dahulu.")
            else:
                detected = guess_language(text)
                if detected not in ("en", "id"):
                    st.error("Bahasa komentar tidak berhasil dideteksi. Masukkan komentar yang lebih jelas atau lebih panjang.")
                elif detected not in available_langs():
                    st.error(f"Model bahasa {LANG_NAMES[detected]} tidak tersedia pada proyek ini.")
                else:
                    render_single_text_result(text, detected)

    with st.container(border=True):
        st.subheader("B. Upload file CSV")
        uploaded = st.file_uploader("Pilih file CSV", type=["csv"], key="prediction_csv")
        if uploaded is not None:
            file_signature = (uploaded.name, uploaded.size)
            if st.session_state.get("upload_signature") != file_signature:
                st.session_state["upload_signature"] = file_signature
                st.session_state["latest_upload_result"] = None
                st.session_state["latest_upload_file"] = None
                st.session_state["latest_upload_total_rows"] = None
            try:
                uploaded.seek(0)
                data = pd.read_csv(uploaded)
            except Exception as error:
                st.error(f"File CSV tidak dapat dibaca: {error}")
                return

            if data.empty or len(data.columns) == 0:
                st.warning("File CSV tidak memiliki baris atau kolom untuk diproses.")
                return

            text_column = st.selectbox("Pilih kolom yang berisi komentar", data.columns, key="csv_text_column")
            max_rows = st.number_input(
                "Jumlah baris yang diproses", min_value=1, max_value=2000,
                value=min(300, len(data)), step=50,
                help="Maksimal 2.000 baris per proses untuk menjaga penggunaan memori.",
            )
            if len(data) > max_rows:
                st.caption(f"File berisi {len(data):,} baris; yang diproses adalah {int(max_rows):,} baris pertama.")
            if st.button("Proses file", key="process_csv", type="primary"):
                result = process_uploaded_data(data, text_column, int(max_rows))
                st.session_state["latest_upload_result"] = result
                st.session_state["latest_upload_file"] = uploaded.name
                st.session_state["latest_upload_total_rows"] = len(data)

        saved_result = st.session_state.get("latest_upload_result")
        if saved_result is not None:
            st.markdown(f"**Hasil terakhir:** {st.session_state.get('latest_upload_file', 'CSV')}")
            render_upload_summary(saved_result, st.session_state.get("latest_upload_total_rows"))


# ---------------------------------------------------------------------------
# Halaman Eksplorasi Topik
# ---------------------------------------------------------------------------
def render_exploration(datasets):
    st.title("Eksplorasi Topik")
    st.caption("Jelajahi distribusi, peta topik, rasio likes, kata kunci, dan komentar representatif dari kedua model.")
    query = st.text_input("Cari topik", placeholder="Cari berdasarkan nama topik atau kata kunci...")
    st.caption("Distribusi jumlah komentar ditampilkan satu kali dan mencakup kedua model. Pencarian hanya menyaring daftar detail topik.")
    render_combined_topic_distribution(datasets)
    for lang in ("en", "id"):
        if lang not in datasets:
            continue
        with st.expander(f"Model bahasa {LANG_NAMES[lang]}", expanded=True):
            render_topic_visualizations(datasets[lang], search_query=query)



def _format_id_number(value, decimals=None):
    """Format angka dengan pemisah ribuan/tanda desimal Indonesia."""
    if value is None:
        return "Belum tersedia"
    if decimals is None:
        try:
            return f"{int(value):,}".replace(",", ".")
        except (TypeError, ValueError):
            return str(value)
    try:
        return f"{float(value):.{decimals}f}".replace(".", ",")
    except (TypeError, ValueError):
        return str(value)


def _find_interpretation(lang, key, label_prefix):
    for label, description in INTERPRETASI.get(lang, {}).get(key, []):
        if label.strip().casefold().startswith(label_prefix.casefold()):
            return description
    return ""


def _comparison_source_parts():
    """Mengurai tabel komparasi dari interpretasi sumber tanpa menulis ulang nilainya."""
    focus = next((description for label, description in PERBANDINGAN
                  if label.strip().casefold() == "fokus pembahasan"), "")
    shared = next((description for label, description in PERBANDINGAN
                   if label.strip().casefold() == "topik yang sama"), "")
    likes = next((description for label, description in PERBANDINGAN
                  if label.strip().casefold() == "pola likes"), "")

    focus_match = re.search(r"(Penonton berbahasa Inggris.+?),\s*sedangkan\s*(penonton Indonesia.+?\.)", focus, re.I)
    if focus_match:
        focus_en, focus_id = focus_match.group(1), focus_match.group(2)
    else:
        focus_en, focus_id = focus, ""

    topic_rows = []
    for match in re.finditer(
        r"(platform PC/PS5|karakter Jason\s*&\s*Lucia)\s*\((\d+(?:[.,]\d+)?%)\s*vs\s*(\d+(?:[.,]\d+)?%)\)",
        shared,
        flags=re.I,
    ):
        topic_label = match.group(1)
        topic_label = topic_label[0].upper() + topic_label[1:]
        topic_rows.append((topic_label, match.group(2), match.group(3)))
    return focus_en, focus_id, topic_rows, likes, shared


def render_final_model_conclusions(datasets):
    """Tampilkan satu konfigurasi model final penelitian: BERTopic Inggris (k=9).

    Konfigurasi dibaca dari metadata model bahasa Inggris. Bagian perbandingan
    bahasa tetap menggunakan interpretasi dan data komparasi yang sudah ada.
    """
    if "en" not in datasets:
        st.info("Metadata model final bahasa Inggris belum tersedia.")
        return

    en_meta = datasets["en"]["meta"]
    method_key = str(en_meta.get("method", "")).casefold()
    method_label = {
        "bertopic": "BERTopic",
        "kmeans": "K-Means",
        "lda": "LDA",
    }.get(method_key, str(en_meta.get("method", "Belum tersedia")))

    topic_count = en_meta.get("k")
    if topic_count is None:
        topic_count = len(en_meta.get("top_words", {}))

    representation_key = str(en_meta.get("representation", "")).casefold()
    representation_label = {
        "embedding": "Sentence embeddings",
        "tfidf": "TF-IDF",
        "bow": "Bag of Words",
    }.get(representation_key, str(en_meta.get("representation", "Belum tersedia")))
    embedding_model = en_meta.get("embedding_model") or "Tidak tercatat pada metadata"

    def make_bullet_list(items):
        rendered = "".join(
            f"<li>{_inline_markdown_to_html(item)}</li>"
            for item in items if str(item).strip()
        )
        return f"<ul class='final-model-bullet-list'>{rendered}</ul>"

    # Ambil interpretasi langsung dari interpretasi.py. Kalimat pola likes
    # dipisah pada klausa pembanding agar terbaca sebagai dua butir ringkas.
    topic_characteristics = _find_interpretation("en", "final", "Karakteristik topik")
    likes_characteristics = _find_interpretation("en", "final", "Pola likes")
    likes_bullets = []
    for part in re.split(r",\s*sedangkan\s*", likes_characteristics, maxsplit=1):
        cleaned = part.strip().rstrip(".")
        if cleaned:
            likes_bullets.append(cleaned[0].upper() + cleaned[1:] + ".")
    final_bullets = [topic_characteristics] + likes_bullets

    st.markdown(
        """
        <style>
        /* Styling netral dibatasi pada Kesimpulan Model Final dan Perbandingan. */
        .final-model-section-title,.language-comparison-title{font-size:27px;font-weight:700;line-height:1.25;color:inherit;margin:8px 0 12px}
        .final-model-neutral-line,.comparison-neutral-line{height:2px;width:100%;background:rgba(206,168,238,.58);border-radius:2px;margin:0 0 20px}
        .final-model-single-card{box-sizing:border-box;width:100%;border:1px solid rgba(206,168,238,.42);border-radius:12px;background:rgba(24,17,52,.74);padding:20px 22px;color:inherit;min-width:0}
        .final-model-single-header{display:flex;align-items:center;justify-content:space-between;gap:18px;flex-wrap:wrap;margin:0 0 16px}
        .final-model-language-title{font-size:22px;font-weight:700;line-height:1.3;margin:0;color:inherit}
        .final-model-config-badge{display:inline-flex;align-items:center;justify-content:center;min-height:48px;box-sizing:border-box;border:1px solid rgba(206,168,238,.38);border-radius:9px;padding:10px 18px;background:rgba(155,107,224,.28);color:inherit;font-size:20px;font-weight:700;text-align:center;overflow-wrap:anywhere}
        .final-model-config-grid{display:grid;grid-template-columns:minmax(132px,.25fr) minmax(0,1fr);column-gap:14px;row-gap:9px;padding:0 0 16px;border-bottom:1px solid rgba(206,168,238,.35)}
        .final-model-config-label{font-size:14.5px;line-height:1.45;color:rgba(222,208,246,.80)}
        .final-model-config-value{font-size:15px;line-height:1.45;font-weight:600;color:inherit;overflow-wrap:anywhere}
        .final-model-encoder{font-weight:500}
        .final-model-subsection-title{font-size:17px;font-weight:700;line-height:1.35;margin:16px 0 9px;color:inherit}
        .final-model-bullet-list{list-style:disc;padding-left:20px;margin:0;font-size:15px;line-height:1.55;color:inherit}
        .final-model-bullet-list li{margin:0 0 8px;padding-left:2px;overflow-wrap:anywhere}
        .final-model-bullet-list li:last-child{margin-bottom:0}
        .final-model-bullet-list li::marker{color:rgba(246,238,255,.90)}
        .language-comparison-card{height:100%;box-sizing:border-box;border:1px solid rgba(206,168,238,.42);border-radius:12px;background:rgba(24,17,52,.74);padding:18px 20px;color:inherit;min-width:0}
        .language-comparison-card-title{font-size:21px;font-weight:700;line-height:1.3;margin:0 0 18px;color:inherit}
        .discussion-focus-table,.shared-topic-table{width:100%;border-collapse:separate;border-spacing:0;table-layout:fixed;font-size:15.5px;line-height:1.45;overflow:hidden;border:1px solid rgba(206,168,238,.4);border-radius:9px}
        .discussion-focus-table th,.discussion-focus-table td,.shared-topic-table th,.shared-topic-table td{padding:12px 13px;border-right:1px solid rgba(206,168,238,.4);border-bottom:1px solid rgba(206,168,238,.4);vertical-align:middle;overflow-wrap:anywhere}
        .discussion-focus-table tr:last-child th,.discussion-focus-table tr:last-child td,.shared-topic-table tbody tr:last-child td{border-bottom:0}
        .discussion-focus-table th:last-child,.discussion-focus-table td:last-child,.shared-topic-table th:last-child,.shared-topic-table td:last-child{border-right:0}
        .discussion-focus-table th{width:25%;background:rgba(155,107,224,.30);color:inherit;font-weight:700;text-align:center}
        .discussion-focus-table td{background:rgba(24,17,52,.74);color:inherit}
        .shared-topic-table thead th{background:rgba(155,107,224,.30);color:inherit;font-weight:700;text-align:center}
        .shared-topic-table thead th:first-child{text-align:left;width:54%}
        .shared-topic-table td{background:rgba(24,17,52,.74);color:inherit}
        .shared-topic-table td:first-child{text-align:left}
        .shared-topic-table td:not(:first-child){text-align:center;font-weight:600}
        .comparison-likes-note{font-size:14px;line-height:1.5;color:inherit;margin:13px 1px 0;padding-top:11px;border-top:1px solid rgba(206,168,238,.28)}
        .comparison-likes-note strong{color:inherit}
        @media(max-width:900px){.final-model-single-card{padding:17px}.final-model-language-title{font-size:20px}.final-model-config-badge{font-size:18px}}
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        "<div class='final-model-section-title'>Kesimpulan Model Final</div>"
        "<div class='final-model-neutral-line'></div>",
        unsafe_allow_html=True,
    )
    final_card_html = (
        "<section class='final-model-single-card'>"
        "<div class='final-model-single-header'>"
        "<div class='final-model-language-title'>Model Final</div>"
        f"<div class='final-model-config-badge'>{html.escape(method_label)} (k = {html.escape(str(topic_count))})</div>"
        "</div>"
        "<div class='final-model-config-grid'>"
        "<div class='final-model-config-label'>Representasi</div>"
        f"<div class='final-model-config-value'>{html.escape(representation_label)}</div>"
        "<div class='final-model-config-label'>Sentence embedding</div>"
        f"<div class='final-model-config-value final-model-encoder'>{html.escape(str(embedding_model))}</div>"
        "</div>"
        "<div class='final-model-subsection-title'>Karakteristik Hasil Model Bahasa Inggris</div>"
        f"{make_bullet_list(final_bullets)}"
        "</section>"
    )
    st.markdown(final_card_html, unsafe_allow_html=True)

    # Bagian perbandingan bahasa tetap menggunakan isi dan angka sumber asli.
    focus_en, focus_id, topic_rows, likes_note, shared_source = _comparison_source_parts()
    st.markdown(
        "<div class='language-comparison-title' style='margin-top:36px'>"
        "Perbandingan Model Bahasa Inggris dan Indonesia</div>"
        "<div class='comparison-neutral-line'></div>",
        unsafe_allow_html=True,
    )
    col_focus, col_shared = st.columns([56, 44], gap="medium")
    with col_focus:
        focus_html = (
            "<div class='language-comparison-card'>"
            "<div class='language-comparison-card-title'>Fokus Pembahasan</div>"
            "<table class='discussion-focus-table'><tbody>"
            f"<tr><th>Inggris (EN)</th><td>{_inline_markdown_to_html(focus_en)}</td></tr>"
            f"<tr><th>Indonesia (ID)</th><td>{_inline_markdown_to_html(focus_id)}</td></tr>"
            "</tbody></table></div>"
        )
        st.markdown(focus_html, unsafe_allow_html=True)
    with col_shared:
        rows_html = "".join(
            "<tr>"
            f"<td>{html.escape(topic)}</td>"
            f"<td>{html.escape(en_pct)}</td>"
            f"<td>{html.escape(id_pct)}</td>"
            "</tr>"
            for topic, en_pct, id_pct in topic_rows
        )
        if not topic_rows:
            rows_html = f"<tr><td colspan='3'>{_inline_markdown_to_html(shared_source)}</td></tr>"
        st.markdown(
            "<div class='language-comparison-card'>"
            "<div class='language-comparison-card-title'>Topik yang Sama</div>"
            "<table class='shared-topic-table'><thead><tr><th>Topik</th><th>EN</th><th>ID</th></tr></thead>"
            f"<tbody>{rows_html}</tbody></table>"
            f"<div class='comparison-likes-note'>{_inline_markdown_to_html(likes_note)}</div>"
            "</div>",
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# Halaman Evaluasi Model
# ---------------------------------------------------------------------------
def render_evaluation(datasets):
    st.title("Evaluasi Model")
    st.caption("Hasil evaluasi dan skenario pengujian untuk kedua bahasa ditampilkan bersamaan tanpa pemilihan bahasa manual.")
    for lang in ("en", "id"):
        if lang not in datasets:
            continue
        with st.expander(f"Evaluasi model bahasa {LANG_NAMES[lang]}", expanded=True):
            render_evaluation_for_language(lang, datasets[lang])

    render_final_model_conclusions(datasets)


# ---------------------------------------------------------------------------
# Halaman Tentang
# ---------------------------------------------------------------------------
def render_about():
    st.title("Tentang GTA VI Topic Explorer")
    with st.container(key="gta_about"):
        st.markdown(
            "Aplikasi ini merupakan prototipe Final Project mata kuliah **Text Mining**, "
            "Program Studi Sains Data, Institut Teknologi Sepuluh Nopember.\n\n"
            "### Deskripsi Proyek\n\n"
            "Aplikasi mengeksplorasi komentar YouTube tentang *Grand Theft Auto VI* untuk mengidentifikasi "
            "topik pembicaraan penonton dan melihat topik yang memperoleh respons likes. Komentar berbahasa "
            "Inggris dan Indonesia dianalisis menggunakan model final masing-masing.\n\n"
            "### Tujuan dan Manfaat Aplikasi\n\n"
            "Aplikasi ini bertujuan membantu memahami topik yang banyak dibicarakan penonton tentang GTA VI "
            "di YouTube, mengetahui topik yang memperoleh respons likes, serta menyajikan ringkasan percakapan "
            "tanpa harus membaca ribuan komentar satu per satu.\n\n"
            "**1. Publik dan Calon Pemain**\n\n"
            "- Memperoleh gambaran mengenai topik yang sering dibicarakan komunitas GTA VI.\n"
            "- Membaca contoh komentar representatif dari setiap topik.\n"
            "- Membandingkan pola pembicaraan komunitas berbahasa Inggris dan Indonesia.\n\n"
            "**2. Perusahaan, Pemasar, dan Analis Media**\n\n"
            "- Mengidentifikasi tema percakapan yang banyak mendapat perhatian audiens.\n"
            "- Melihat topik dengan jumlah likes tinggi sebagai indikator respons audiens.\n"
            "- Memanfaatkan hasil eksplorasi sebagai masukan awal dalam memahami perhatian audiens terhadap suatu produk.\n\n"
            "**3. Game Developer, Publisher, dan Tim Komunitas**\n\n"
            "- Mengidentifikasi aspek permainan yang sering dibicarakan, seperti gameplay, grafik, performa, dan cerita.\n"
            "- Mengetahui topik yang memperoleh banyak respons sebagai bahan pertimbangan dalam memahami perhatian komunitas.\n"
            "- Mengeksplorasi topik dari komentar baru melalui fitur Input & Prediksi.\n\n"
            "**4. Akademisi dan Peneliti**\n\n"
            "- Menunjukkan penerapan metode Text Clustering dan Topic Modelling pada komentar media sosial berbahasa campuran.\n"
            "- Membandingkan hasil penerapan berbagai representasi teks dan algoritma clustering.\n"
            "- Menyajikan hasil evaluasi model secara terstruktur sebagai bahan pembelajaran dan penelitian.\n\n"
            "### Sumber Data\n\n"
            "Komentar utama (*top-level comments*) dari video YouTube tentang GTA VI yang diperoleh melalui "
            "YouTube Data API v3. Kriteria pengumpulan dan periode pengambilan data mengikuti dataset penelitian."
        )

        # Periode dan daftar video hanya tampil bila log scraping tersedia (fungsi lama dipertahankan).
        log_path = os.path.join(ROOT, "data", "raw", "scrape_log.csv")
        if os.path.exists(log_path):
            log = pd.read_csv(log_path)
            if "scraped_at" in log.columns and log["scraped_at"].notna().any():
                dates = pd.to_datetime(log["scraped_at"], errors="coerce").dropna()
                if len(dates):
                    st.markdown(f"**Periode scraping:** {dates.min():%Y-%m-%d} s/d {dates.max():%Y-%m-%d}")
            st.markdown("**Sumber video:**")
            available_columns = [column for column in
                                 ["title", "channel", "video_type", "kept_after_release"]
                                 if column in log.columns]
            if available_columns:
                st.dataframe(log[available_columns].rename(
                    columns={"kept_after_release": "komentar"}), width="stretch", hide_index=True)
            else:
                st.info("Detail sumber video belum tersedia pada log scraping.")

        st.markdown(
            "### Metodologi Penelitian\n\n"
            "Scraping komentar → preprocessing (case folding, cleaning, normalisasi slang, stopword removal, "
            "stemming/lemmatization) → representasi teks (BoW, TF-IDF, sentence embeddings) → "
            "clustering/topic modelling (K-Means, LDA, BERTopic) → evaluasi (Silhouette Score, "
            "Davies-Bouldin Index, coherence, dan topic diversity).\n\n"
            "### Tahapan Penelitian\n\n"
            "Pengumpulan data, preprocessing dan EDA, skenario pengujian, pemodelan final, evaluasi, dan "
            "penyajian hasil melalui aplikasi.\n\n"
            "### Batasan Analisis\n\n"
            "- Hasil analisis hanya merepresentasikan komentar YouTube dari video yang termasuk dalam dataset penelitian.\n"
            "- Aplikasi mengidentifikasi topik pembicaraan, bukan menentukan sentimen positif atau negatif.\n"
            "- Jumlah likes digunakan sebagai indikator respons terhadap komentar, bukan ukuran langsung kepuasan atau persetujuan penonton.\n"
            "- Hasil clustering bersifat eksploratif sehingga interpretasi topik tetap memerlukan pemahaman manusia.\n\n"
            "### Anggota Kelompok\n\n"
            "- Sharliz Mayalpen Zafirah – 5052241003\n"
            "- Athaya Salsabila Alhen – 5052241004\n"
            "- Nabila Chesaria Octavia Putri – 5052241006\n"
            "- Amelia Widiastuti – 5052241007"
        )


# ---------------------------------------------------------------------------
# Sidebar dan navigasi utama
# ---------------------------------------------------------------------------
langs = available_langs()
if not langs:
    st.error("Belum ada model di folder models/. Jalankan notebook pemodelan final terlebih dahulu.")
    st.stop()

datasets = {lang: load_dataset(lang) for lang in langs}

st.sidebar.title("GTA VI Topic Explorer")
st.sidebar.caption("Eksplorasi topik komentar YouTube GTA VI")
st.sidebar.markdown("**Navigasi utama**")
page = st.sidebar.radio("Pilih halaman", PAGE_NAMES, index=0, label_visibility="collapsed")
st.sidebar.divider()

st.sidebar.markdown("**Dataset Overview**")
all_comments = sum(len(dataset["docs"]) for dataset in datasets.values())
st.sidebar.metric("Total komentar", f"{all_comments:,}")
for lang in ("en", "id"):
    if lang in datasets:
        meta = datasets[lang]["meta"]
        st.sidebar.caption(
            f"{LANG_NAMES[lang]}: {len(datasets[lang]['docs']):,} komentar · "
            f"{len(meta.get('top_words', {}))} topik"
        )

with st.sidebar.expander("Informasi Model", expanded=False):
    st.markdown(
        """
        <style>
        .gta-sidebar-model-stack{display:flex;flex-direction:column;gap:15px;width:100%}
        .gta-sidebar-model-card{box-sizing:border-box;width:100%;border:1px solid rgba(206,168,238,.4);border-radius:11px;background:rgba(24,17,52,.74);padding:15px 15px 16px;color:inherit}
        .gta-sidebar-model-label{display:inline-block;margin:0 0 9px;padding:5px 9px;border:1px solid rgba(206,168,238,.4);border-radius:8px;background:rgba(155,107,224,.24);font-size:19px;font-weight:700;line-height:1.25;color:inherit}
        .gta-sidebar-model-row{display:grid;grid-template-columns:31px 1px minmax(0,1fr);gap:11px;align-items:center;margin-top:12px;min-width:0}
        .gta-sidebar-model-icon{width:27px;height:27px;color:inherit;display:flex;align-items:center;justify-content:center}
        .gta-sidebar-model-icon svg{width:25px;height:25px;fill:none;stroke:currentColor;stroke-width:1.7;stroke-linecap:round;stroke-linejoin:round}
        .gta-sidebar-model-separator{width:1px;min-height:34px;background:rgba(206,168,238,.5)}
        .gta-sidebar-model-copy{font-size:14.5px;line-height:1.5;min-width:0;overflow-wrap:anywhere}
        .gta-sidebar-model-copy strong{font-weight:700}
        .gta-sidebar-model-notice{box-sizing:border-box;width:100%;display:grid;grid-template-columns:31px 1px minmax(0,1fr);gap:11px;align-items:center;border:1px dashed rgba(206,168,238,.5);border-radius:10px;background:rgba(24,17,52,.60);padding:14px 15px;margin-top:1px}
        .gta-sidebar-model-notice .gta-sidebar-model-separator{min-height:58px}
        .gta-sidebar-model-notice-title{font-size:15.5px;font-weight:700;line-height:1.35;margin:0 0 4px}
        .gta-sidebar-model-notice-copy{font-size:13.5px;line-height:1.5;color:rgba(222,208,246,.82);margin:0}
        </style>
        """,
        unsafe_allow_html=True,
    )
    model_cards_html = []
    for lang in ("en", "id"):
        if lang not in datasets:
            continue
        meta = datasets[lang]["meta"]
        method = str(meta.get("method", "Belum tersedia")).upper()
        representation = meta.get("representation", "Belum tersedia")
        if representation == "embedding":
            representation = "Sentence embeddings"
        elif representation == "tfidf":
            representation = "TF-IDF"
        elif representation == "bow":
            representation = "Bag of Words"
        topic_count = len(meta.get("top_words", {}))
        language_label = LANG_NAMES[lang]
        model_cards_html.append(
            "<div class='gta-sidebar-model-card'>"
            f"<div class='gta-sidebar-model-label'>{html.escape(language_label)}</div>"
            "<div class='gta-sidebar-model-row'>"
            "<div class='gta-sidebar-model-icon'><svg viewBox='0 0 24 24'><path d='M12 3 21 8 12 13 3 8 12 3Z'/><path d='m3 12 9 5 9-5'/><path d='m3 16 9 5 9-5'/></svg></div>"
            "<div class='gta-sidebar-model-separator'></div>"
            f"<div class='gta-sidebar-model-copy'>Algoritma final: <strong>{html.escape(method)}</strong></div>"
            "</div>"
            "<div class='gta-sidebar-model-row'>"
            "<div class='gta-sidebar-model-icon'><svg viewBox='0 0 24 24'><path d='m8 5-6 7 6 7'/><path d='m16 5 6 7-6 7'/><path d='m14 3-4 18'/></svg></div>"
            "<div class='gta-sidebar-model-separator'></div>"
            f"<div class='gta-sidebar-model-copy'>Representasi: <strong>{html.escape(str(representation))}</strong></div>"
            "</div>"
            "<div class='gta-sidebar-model-row'>"
            "<div class='gta-sidebar-model-icon'><svg viewBox='0 0 24 24'><circle cx='12' cy='5' r='3'/><circle cx='5' cy='19' r='3'/><circle cx='19' cy='19' r='3'/><path d='m10.5 7.5-4 8.5M13.5 7.5l4 8.5M8 19h8'/></svg></div>"
            "<div class='gta-sidebar-model-separator'></div>"
            f"<div class='gta-sidebar-model-copy'>Jumlah topik: <strong>{topic_count}</strong></div>"
            "</div></div>"
        )
    st.markdown(
        "<div class='gta-sidebar-model-stack'>" + "".join(model_cards_html) +
        "<div class='gta-sidebar-model-notice'>"
        "<div class='gta-sidebar-model-icon'><svg viewBox='0 0 24 24'><circle cx='12' cy='12' r='9'/><path d='M12 11v5'/><path d='M12 8h.01'/></svg></div>"
        "<div class='gta-sidebar-model-separator'></div>"
        "<div><div class='gta-sidebar-model-notice-title'>Deteksi bahasa otomatis</div>"
        "<p class='gta-sidebar-model-notice-copy'>Inggris dan Indonesia. Tidak ada pemilihan model manual.</p></div>"
        "</div></div>",
        unsafe_allow_html=True,
    )

st.sidebar.caption("Dataset: komentar YouTube tentang GTA VI setelah rilis.")

if page == "Dashboard":
    render_dashboard(datasets)
elif page == "Input & Prediksi":
    render_input_page()
elif page == "Eksplorasi Topik":
    render_exploration(datasets)
elif page == "Evaluasi Model":
    render_evaluation(datasets)
else:
    render_about()
