"""
Representasi teks, model clustering/topic modelling, metrik evaluasi, dan penyimpanan model final.

Dipakai oleh notebook skenario pengujian, notebook model final, dan aplikasi Streamlit.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)

RANDOM_STATE = 42
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"  # mendukung Inggris & Indonesia

# ---------------------------------------------------------------------------
# Representasi teks
# ---------------------------------------------------------------------------

def make_vectorizer(kind="tfidf", min_df=5, max_df=0.5, ngram_range=(1, 2), max_features=20000):
    """kind: 'bow' (CountVectorizer) atau 'tfidf' (TfidfVectorizer)."""
    cls = CountVectorizer if kind == "bow" else TfidfVectorizer
    return cls(min_df=min_df, max_df=max_df, ngram_range=ngram_range, max_features=max_features)


def fit_vectorizer(texts, kind="tfidf", **kwargs):
    vec = make_vectorizer(kind, **kwargs)
    X = vec.fit_transform(texts)
    return vec, X


def get_embeddings(texts, cache_path=None, model_name=EMBEDDING_MODEL, batch_size=64):
    """Sentence embeddings (dinormalisasi). Disimpan ke cache .npy agar tidak dihitung ulang."""
    if cache_path and os.path.exists(cache_path):
        emb = np.load(cache_path)
        if len(emb) == len(texts):
            return emb
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    emb = model.encode(list(texts), batch_size=batch_size, show_progress_bar=True,
                       normalize_embeddings=True)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.save(cache_path, emb)
    return emb


def reduce_dim(X, method="none", n_components=50):
    """Reduksi dimensi sebelum clustering: 'none', 'pca', atau 'umap'."""
    if method == "none":
        return X
    dense = X.toarray() if hasattr(X, "toarray") else X
    if method == "pca":
        return PCA(n_components=min(n_components, dense.shape[1] - 1), random_state=RANDOM_STATE).fit_transform(dense)
    if method == "umap":
        import umap

        return umap.UMAP(n_components=min(n_components, 15), n_neighbors=15, min_dist=0.0,
                         metric="cosine", random_state=RANDOM_STATE).fit_transform(dense)
    raise ValueError(method)


def to_2d(X, method="umap"):
    """Koordinat 2D untuk scatter plot."""
    dense = X.toarray() if hasattr(X, "toarray") else X
    if method == "umap":
        import umap

        return umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, metric="cosine",
                         random_state=RANDOM_STATE).fit_transform(dense)
    return PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(dense)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def run_kmeans(X, k):
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    labels = km.fit_predict(X)
    return km, labels


def run_lda(X_bow, n_topics):
    lda = LatentDirichletAllocation(n_components=n_topics, learning_method="batch",
                                    max_iter=30, random_state=RANDOM_STATE)
    doc_topic = lda.fit_transform(X_bow)
    return lda, doc_topic.argmax(axis=1), doc_topic


def run_bertopic(docs_clean, embeddings, min_topic_size=30, nr_topics=None, lang="en", n_clusters=None):
    """
    BERTopic dengan embeddings yang sudah dihitung dari text_light.
    Kata topik diambil dari text_clean (docs_clean) agar bersih dari stopword.
    n_clusters=None -> HDBSCAN (jumlah topik otomatis, ada outlier -1)
    n_clusters=k    -> K-Means di dalam BERTopic (tepat k topik, tanpa outlier)
    """
    from bertopic import BERTopic
    from bertopic.vectorizers import ClassTfidfTransformer
    from hdbscan import HDBSCAN
    from umap import UMAP

    umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine",
                      random_state=RANDOM_STATE)
    if n_clusters:
        hdb = KMeans(n_clusters=n_clusters, n_init=10, random_state=RANDOM_STATE)
    else:
        hdb = HDBSCAN(min_cluster_size=min_topic_size, metric="euclidean",
                      cluster_selection_method="eom", prediction_data=True)
    # PENTING: BERTopic menerapkan vectorizer pada gabungan dokumen PER TOPIK, jadi min_df di sini
    # berarti "muncul di >= n topik". min_df > 1 justru menyisakan kata umum, maka dibiarkan 1.
    vectorizer = CountVectorizer(min_df=1, ngram_range=(1, 2))
    # reduce_frequent_words: kurangi bobot kata yang muncul merata di semua topik ("good", "love")
    ctfidf = ClassTfidfTransformer(reduce_frequent_words=True)
    model = BERTopic(umap_model=umap_model, hdbscan_model=hdb, vectorizer_model=vectorizer,
                     ctfidf_model=ctfidf, nr_topics=nr_topics, calculate_probabilities=False,
                     verbose=False)
    topics, _ = model.fit_transform(list(docs_clean), embeddings)
    return model, np.array(topics)


# ---------------------------------------------------------------------------
# Kata kunci per cluster
# ---------------------------------------------------------------------------

def top_words_per_cluster(labels, X_tfidf, feature_names, n=10):
    """Kata dengan rata-rata TF-IDF tertinggi di tiap cluster (cluster -1 / outlier dilewati)."""
    labels = np.asarray(labels)
    words = {}
    for c in sorted(set(labels)):
        if c == -1:
            continue
        mean = np.asarray(X_tfidf[labels == c].mean(axis=0)).ravel()
        words[int(c)] = [feature_names[i] for i in mean.argsort()[::-1][:n]]
    return words


def top_words_lda(lda, feature_names, n=10):
    return {i: [feature_names[j] for j in comp.argsort()[::-1][:n]] for i, comp in enumerate(lda.components_)}


def top_words_bertopic(model, n=10):
    out = {}
    for t in model.get_topics():
        if t == -1:
            continue
        out[int(t)] = [w for w, _ in model.get_topic(t)[:n]]
    return out


# ---------------------------------------------------------------------------
# Evaluasi
# ---------------------------------------------------------------------------

def coherence_cv(topic_words, tokenized_texts, dictionary=None):
    """Topic coherence c_v (0-1, makin tinggi makin baik). Bigram dipecah jadi kata tunggal."""
    from gensim.corpora import Dictionary
    from gensim.models.coherencemodel import CoherenceModel
    if dictionary is None:
        dictionary = Dictionary(tokenized_texts)
    topics = []
    for words in topic_words.values():
        flat = []
        for w in words:
            for part in w.split():
                if part in dictionary.token2id and part not in flat:
                    flat.append(part)
        if len(flat) >= 2:
            topics.append(flat[:10])
    if not topics:
        return np.nan
    cm = CoherenceModel(topics=topics, texts=tokenized_texts, dictionary=dictionary,
                        coherence="c_v", processes=1)
    return cm.get_coherence()


def topic_diversity(topic_words, n=10):
    """Proporsi kata unik di antara top-n kata semua topik (1 = tidak ada kata yang berulang)."""
    words = [w for ws in topic_words.values() for w in ws[:n]]
    return len(set(words)) / len(words) if words else np.nan


def internal_metrics(X, labels, sample_size=5000):
    """Silhouette (cosine), Davies-Bouldin, Calinski-Harabasz. Outlier (-1) tidak dihitung."""
    labels = np.asarray(labels)
    mask = labels != -1
    Xm, lm = X[mask], labels[mask]
    if len(set(lm)) < 2:
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    dense = Xm.toarray() if hasattr(Xm, "toarray") else Xm
    sil = silhouette_score(Xm, lm, metric="cosine",
                           sample_size=min(sample_size, len(lm)), random_state=RANDOM_STATE)
    return {
        "silhouette": sil,
        "davies_bouldin": davies_bouldin_score(dense, lm),
        "calinski_harabasz": calinski_harabasz_score(dense, lm),
    }


def evaluate(X_space, labels, topic_words, tokenized_texts, dictionary=None):
    """Satu baris hasil evaluasi lengkap untuk tabel skenario."""
    labels = np.asarray(labels)
    sizes = pd.Series(labels[labels != -1]).value_counts()
    res = internal_metrics(X_space, labels)
    res.update(
        coherence_cv=coherence_cv(topic_words, tokenized_texts, dictionary),
        topic_diversity=topic_diversity(topic_words),
        n_clusters=len(sizes),
        outlier_pct=float((labels == -1).mean() * 100),
        largest_cluster_pct=float(sizes.max() / len(labels) * 100) if len(sizes) else np.nan,
    )
    return res


# ---------------------------------------------------------------------------
# Ringkasan cluster (termasuk analisis likes)
# ---------------------------------------------------------------------------

def representative_docs(X, labels, texts, centers=None, n=5):
    """Komentar paling dekat ke pusat cluster (atau rata-rata cluster bila tidak ada pusat)."""
    labels = np.asarray(labels)
    out = {}
    for c in sorted(set(labels)):
        if c == -1:
            continue
        idx = np.where(labels == c)[0]
        Xc = X[idx]
        center = centers[c] if centers is not None else np.asarray(Xc.mean(axis=0)).ravel()
        dense = Xc.toarray() if hasattr(Xc, "toarray") else Xc
        dist = np.linalg.norm(dense - center, axis=1)
        out[int(c)] = [texts[i] for i in idx[dist.argsort()[:n]]]
    return out


def likes_summary(df, labels, like_col="like_count"):
    """Angle 'topik paling disetujui': statistik likes per cluster."""
    d = df.assign(cluster=np.asarray(labels))
    d = d[d["cluster"] != -1]
    total_likes = d[like_col].sum()
    g = d.groupby("cluster")[like_col]
    summ = pd.DataFrame({
        "jumlah_komentar": g.size(),
        "pct_komentar": g.size() / len(d) * 100,
        "total_likes": g.sum(),
        "pct_likes": g.sum() / total_likes * 100 if total_likes else 0,
        # sebagian besar komentar YouTube tidak mendapat like, sehingga median sering 0;
        # karena itu dipakai proporsi komentar yang mendapat like
        "pct_disukai": g.apply(lambda s: (s >= 1).mean() * 100),
        "pct_likes_10plus": g.apply(lambda s: (s >= 10).mean() * 100),
        "median_likes": g.median(),
        "mean_likes": g.mean(),
    })
    # rasio > 1: topik mendapat bagian likes lebih besar daripada bagian komentarnya
    summ["rasio_likes_vs_komentar"] = summ["pct_likes"] / summ["pct_komentar"]
    return summ.sort_values("rasio_likes_vs_komentar", ascending=False)


# ---------------------------------------------------------------------------
# Simpan / muat model final untuk Streamlit
# ---------------------------------------------------------------------------

def save_final(out_dir, method, representation, model, vectorizer, labels, df, topic_words,
               rep_docs, coords_2d, cluster_names=None, embedding_model=EMBEDDING_MODEL,
               extra_meta=None):
    """
    method: 'kmeans' | 'lda' | 'bertopic'
    representation: 'tfidf' | 'bow' | 'embedding'
    """
    os.makedirs(out_dir, exist_ok=True)
    # hapus artefak model lama agar Streamlit tidak memuat model dari percobaan sebelumnya
    import shutil
    shutil.rmtree(os.path.join(out_dir, "bertopic"), ignore_errors=True)
    for old in ("model.joblib", "vectorizer.joblib"):
        if os.path.exists(os.path.join(out_dir, old)):
            os.remove(os.path.join(out_dir, old))
    labels = np.asarray(labels)
    if method == "bertopic":
        model.save(os.path.join(out_dir, "bertopic"), serialization="safetensors",
                   save_ctfidf=True, save_embedding_model=embedding_model)
    else:
        joblib.dump(model, os.path.join(out_dir, "model.joblib"))
    if vectorizer is not None:
        joblib.dump(vectorizer, os.path.join(out_dir, "vectorizer.joblib"))

    if cluster_names is None:
        cluster_names = {c: ", ".join(w[:3]) for c, w in topic_words.items()}

    likes = likes_summary(df, labels).reset_index()
    likes["cluster"] = likes["cluster"].astype(int)
    meta = {
        "method": method,
        "representation": representation,
        "embedding_model": embedding_model if representation == "embedding" or method == "bertopic" else None,
        "n_docs": int(len(labels)),
        "cluster_names": {str(k): v for k, v in cluster_names.items()},
        "top_words": {str(k): v for k, v in topic_words.items()},
        "representative_docs": {str(k): v for k, v in rep_docs.items()},
        "likes": likes.to_dict("records"),
    }
    if extra_meta:
        meta.update(extra_meta)
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=float)

    viz = pd.DataFrame({
        "x": coords_2d[:, 0], "y": coords_2d[:, 1], "cluster": labels,
        "text": df["text_light"].values, "text_clean": df["text_clean"].values,
        "like_count": df["like_count"].values,
        "video_type": df["video_type"].values if "video_type" in df else "",
    })
    viz.to_csv(os.path.join(out_dir, "docs_clusters.csv"), index=False)


def load_meta(out_dir):
    with open(os.path.join(out_dir, "meta.json"), encoding="utf-8") as f:
        return json.load(f)
