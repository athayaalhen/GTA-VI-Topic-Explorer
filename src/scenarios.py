"""
Empat skenario pengujian (satu per anggota). Setiap fungsi mengembalikan DataFrame hasil
yang langsung bisa dimasukkan ke laporan bab Hasil dan Pembahasan.

Prinsip: saat satu faktor diuji, faktor lain dibuat tetap.
Setting tetap (default):
- representasi  : TF-IDF (unigram + bigram)
- algoritma     : K-Means
- jumlah cluster: K_FIXED (ganti dengan k terbaik dari Skenario 4 bila sudah ada)
- preprocessing : lengkap (normalisasi slang, stopword, stemming/lemmatization, >= 3 kata)
"""
import os
import time

import numpy as np
import pandas as pd
from gensim.corpora import Dictionary

from src import modeling as M
from src.preprocessing import run_pipeline

K_FIXED = 8
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_processed(lang):
    df = pd.read_csv(os.path.join(ROOT, "data", "processed", f"comments_{lang}.csv"))
    df["text_clean"] = df["text_clean"].fillna("")
    df["text_light"] = df["text_light"].fillna("")
    return df


def _tokens(texts):
    toks = [t.split() for t in texts]
    return toks, Dictionary(toks)


def embeddings_for(df, lang):
    cache = os.path.join(ROOT, "data", "processed", f"embeddings_{lang}.npy")
    return M.get_embeddings(df["text_light"].tolist(), cache_path=cache)


# ---------------------------------------------------------------------------
# Skenario 1 - Anggota 1: variasi preprocessing
# ---------------------------------------------------------------------------
def scenario1_preprocessing(raw_df, lang, k=K_FIXED):
    variants = [
        ("lengkap (baseline)", dict(min_words=3, stem=True, normalize_slang=True)),
        ("tanpa stemming/lemmatization", dict(min_words=3, stem=False, normalize_slang=True)),
        ("filter panjang >= 5 kata", dict(min_words=5, stem=True, normalize_slang=True)),
    ]
    if lang == "id":
        variants.append(("tanpa normalisasi slang", dict(min_words=3, stem=True, normalize_slang=False)))

    # deteksi bahasa cukup sekali (paling lama), lalu dipakai ulang di semua variasi
    if "lang" not in raw_df.columns:
        from src.preprocessing import detect_languages_cached
        raw_df = raw_df.assign(lang=detect_languages_cached(raw_df["text"].tolist()))

    rows = []
    for name, kw in variants:
        res, _ = run_pipeline(raw_df, languages=(lang,), verbose=False, **kw)
        d = res[lang]
        vec, X = M.fit_vectorizer(d["text_clean"], "tfidf")
        _, labels = M.run_kmeans(X, k)
        words = M.top_words_per_cluster(labels, X, vec.get_feature_names_out())
        toks, dic = _tokens(d["text_clean"])
        r = M.evaluate(X, labels, words, toks, dic)
        rows.append({"variasi": name, "jumlah_dokumen": len(d), "jumlah_fitur": X.shape[1], **r})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Skenario 2 - Anggota 2: perbandingan ekstraksi fitur
# ---------------------------------------------------------------------------
def scenario2_features(df, lang, k=K_FIXED, embeddings=None):
    toks, dic = _tokens(df["text_clean"])
    tfidf_vec, X_tfidf = M.fit_vectorizer(df["text_clean"], "tfidf")
    names = tfidf_vec.get_feature_names_out()
    bow_vec, X_bow = M.fit_vectorizer(df["text_clean"], "bow")
    if embeddings is None:
        embeddings = embeddings_for(df, lang)

    rows = []
    for name, X in [("Bag of Words", X_bow), ("TF-IDF", X_tfidf), ("Sentence embeddings", embeddings)]:
        t0 = time.time()
        _, labels = M.run_kmeans(X, k)
        # kata kunci selalu diambil dari TF-IDF agar coherence dibandingkan dengan cara yang sama
        words = M.top_words_per_cluster(labels, X_tfidf, names)
        r = M.evaluate(X, labels, words, toks, dic)
        rows.append({"representasi": name, "dimensi": X.shape[1], "waktu_detik": round(time.time() - t0, 1), **r})
    out = pd.DataFrame(rows)
    out.attrs["catatan"] = ("Silhouette/DBI dihitung di ruang representasinya masing-masing, jadi bandingkan "
                            "terutama coherence_cv dan topic_diversity antar representasi.")
    return out


# ---------------------------------------------------------------------------
# Skenario 3 - Anggota 3: perbandingan algoritma
# ---------------------------------------------------------------------------
def scenario3_algorithms(df, lang, k=K_FIXED, embeddings=None, bertopic_min_size=None):
    toks, dic = _tokens(df["text_clean"])
    tfidf_vec, X_tfidf = M.fit_vectorizer(df["text_clean"], "tfidf")
    names = tfidf_vec.get_feature_names_out()
    bow_vec, X_bow = M.fit_vectorizer(df["text_clean"], "bow", ngram_range=(1, 1))
    if embeddings is None:
        embeddings = embeddings_for(df, lang)
    if bertopic_min_size is None:
        bertopic_min_size = max(15, len(df) // 200)

    rows, labels_all = [], {}

    t0 = time.time()
    _, lab = M.run_kmeans(X_tfidf, k)
    words = M.top_words_per_cluster(lab, X_tfidf, names)
    rows.append(("K-Means + TF-IDF", lab, words, time.time() - t0))

    t0 = time.time()
    _, lab = M.run_kmeans(embeddings, k)
    words = M.top_words_per_cluster(lab, X_tfidf, names)
    rows.append(("K-Means + embeddings", lab, words, time.time() - t0))

    t0 = time.time()
    lda, lab, _ = M.run_lda(X_bow, k)
    words = M.top_words_lda(lda, bow_vec.get_feature_names_out())
    rows.append(("LDA + BoW", lab, words, time.time() - t0))

    t0 = time.time()
    bt, lab = M.run_bertopic(df["text_clean"].tolist(), embeddings, min_topic_size=bertopic_min_size, lang=lang)
    words = M.top_words_bertopic(bt)
    rows.append(("BERTopic (jumlah topik otomatis)", lab, words, time.time() - t0))

    # versi dengan tepat k topik (K-Means di dalam BERTopic) agar sebanding dengan algoritma lain
    t0 = time.time()
    bt_k, lab = M.run_bertopic(df["text_clean"].tolist(), embeddings, n_clusters=k, lang=lang)
    words = M.top_words_bertopic(bt_k)
    rows.append((f"BERTopic (k = {k})", lab, words, time.time() - t0))

    out = []
    for name, lab, words, sec in rows:
        # silhouette semua algoritma dihitung di ruang embeddings yang sama agar adil
        r = M.evaluate(embeddings, lab, words, toks, dic)
        out.append({"algoritma": name, "waktu_detik": round(sec, 1), **r})
        labels_all[name] = (lab, words)
    out = pd.DataFrame(out)
    out.attrs["catatan"] = "Silhouette/DBI/CH semua algoritma dihitung pada ruang sentence embeddings yang sama."
    return out, labels_all


# ---------------------------------------------------------------------------
# Skenario 4 - Anggota 4: variasi jumlah cluster / topik
# ---------------------------------------------------------------------------
def scenario4_k(df, lang, k_range=range(3, 16), representation="tfidf", embeddings=None):
    toks, dic = _tokens(df["text_clean"])
    tfidf_vec, X_tfidf = M.fit_vectorizer(df["text_clean"], "tfidf")
    names = tfidf_vec.get_feature_names_out()
    if representation == "embedding":
        X = embeddings if embeddings is not None else embeddings_for(df, lang)
    else:
        X = X_tfidf
    bow_vec, X_bow = M.fit_vectorizer(df["text_clean"], "bow", ngram_range=(1, 1))
    bow_names = bow_vec.get_feature_names_out()

    rows = []
    for k in k_range:
        km, lab = M.run_kmeans(X, k)
        words = M.top_words_per_cluster(lab, X_tfidf, names)
        r = M.evaluate(X, lab, words, toks, dic)
        lda, _, _ = M.run_lda(X_bow, k)
        lda_words = M.top_words_lda(lda, bow_names)
        rows.append({
            "k": k,
            "kmeans_inertia": km.inertia_,
            "kmeans_silhouette": r["silhouette"],
            "kmeans_davies_bouldin": r["davies_bouldin"],
            "kmeans_calinski_harabasz": r["calinski_harabasz"],
            "kmeans_coherence_cv": r["coherence_cv"],
            "kmeans_largest_cluster_pct": r["largest_cluster_pct"],
            "lda_coherence_cv": M.coherence_cv(lda_words, toks, dic),
            "lda_perplexity": lda.perplexity(X_bow),
        })
        print(f"k={k:2d} | silhouette={r['silhouette']:.3f} | DBI={r['davies_bouldin']:.2f} "
              f"| coherence KM={r['coherence_cv']:.3f} | coherence LDA={rows[-1]['lda_coherence_cv']:.3f}")
    return pd.DataFrame(rows)


def suggest_k(res4):
    """Kandidat k: skor gabungan (silhouette + coherence dinormalisasi, DBI dibalik)."""
    r = res4.copy()

    def norm(s):
        return (s - s.min()) / (s.max() - s.min()) if s.max() > s.min() else s * 0

    r["skor_gabungan"] = (norm(r["kmeans_silhouette"]) + norm(r["kmeans_coherence_cv"])
                          + (1 - norm(r["kmeans_davies_bouldin"]))) / 3
    return int(r.loc[r["skor_gabungan"].idxmax(), "k"]), r
