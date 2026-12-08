"""
Preprocessing komentar YouTube GTA VI untuk dua bahasa: Inggris ('en') dan Indonesia ('id').

File ini dipakai oleh notebook DAN aplikasi Streamlit, supaya teks baru di Streamlit
diproses dengan cara yang persis sama seperti saat training.

Dua versi teks dihasilkan:
- text_light : pembersihan ringan (tanpa stopword removal/stemming), untuk sentence embeddings & BERTopic
- text_clean : pembersihan penuh, untuk BoW / TF-IDF / LDA / K-Means
"""
import html
import os
import re
from functools import lru_cache

import emoji
import pandas as pd
import simplemma
from langdetect import DetectorFactory, LangDetectException, detect
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

DetectorFactory.seed = 0  # hasil deteksi bahasa konsisten tiap dijalankan

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESOURCES = os.path.join(ROOT, "data", "resources")

# ---------------------------------------------------------------------------
# Kamus dan stopword
# ---------------------------------------------------------------------------
# Kata yang muncul di hampir semua komentar dan tidak membedakan topik.
DOMAIN_STOPWORDS = {
    "gta", "vi", "gta6", "gtavi", "gta5", "gtav", "game", "games", "video", "videos", "vid",
    "bro", "bruh", "guys", "guy", "man", "dude", "lol", "lmao", "haha", "hahaha", "omg",
    "like", "just", "really", "im", "dont", "cant", "thats", "its", "ive", "youre", "u", "ur",
    "bang", "bg", "min", "kak", "wkwk", "wkwkwk", "wkwkwkwk", "awokawok", "gan", "nya",
    "yg", "aja", "sih", "deh", "dong", "nih", "kok", "kan", "ya", "yaa", "yah", "gak", "ga", "nggak", "banget", "bgt",
}
# Catatan: "gak/ga/nggak" (tidak) sengaja dibuang karena tidak membedakan topik.
# Kalau nanti ingin analisis sentimen, keluarkan kata negasi dari daftar ini.

# Ditambahkan setelah melihat 20 kata tersering pada data asli (notebook 02):
# kata ganti/pengisi informal yang tidak ada di kamus slang maupun daftar stopword.
EXTRA_ID_STOPWORDS = {
    "gue", "gua", "gw", "lu", "lo", "loe", "elu", "elo", "kalo", "klo", "kayak", "kyk", "kek",
    "biar", "bikin", "pas", "orang", "udah", "udh", "dah", "emang", "gimana", "gmn", "gitu", "gini",
    "aku", "kamu", "doang", "mah", "tuh", "lah", "kah", "kak", "bro", "sis", "om",
}
# Kata kerja/kata umum bahasa Inggris yang muncul di semua topik.
EXTRA_EN_STOPWORDS = {
    "make", "say", "think", "want", "thing", "way", "look", "feel", "know", "time", "got", "get",
    "gonna", "wanna", "gotta", "yeah", "yes", "oh", "ok", "okay", "actually", "literally", "lot",
}

EN_STOPWORDS = set(ENGLISH_STOP_WORDS) | DOMAIN_STOPWORDS | EXTRA_EN_STOPWORDS


def _load_id_stopwords():
    words = set(StopWordRemoverFactory().get_stop_words())
    path = os.path.join(RESOURCES, "stopwords-id.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            words |= {w.strip() for w in f if w.strip()}
    return words | DOMAIN_STOPWORDS | EXTRA_ID_STOPWORDS


def _load_slang_dict():
    """Kamus alay (Salsabila et al., 2018): slang -> kata baku."""
    path = os.path.join(RESOURCES, "colloquial-indonesian-lexicon.csv")
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path, usecols=["slang", "formal"]).dropna()
    df = df.drop_duplicates("slang")
    return dict(zip(df["slang"].str.lower(), df["formal"].str.lower()))


ID_STOPWORDS = _load_id_stopwords()
SLANG_ID = _load_slang_dict()
_STEMMER_ID = StemmerFactory().create_stemmer()

# ---------------------------------------------------------------------------
# Pola regex
# ---------------------------------------------------------------------------
RE_URL = re.compile(r"https?://\S+|www\.\S+")
RE_MENTION = re.compile(r"@[\w.\-]+")
RE_TIMESTAMP = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
RE_HASHTAG = re.compile(r"#(\w+)")
RE_NON_ALPHA = re.compile(r"[^a-z0-9\s]")  # angka dipertahankan dulu: ps5, 4k, 60fps bermakna
RE_REPEAT = re.compile(r"(.)\1{2,}")  # 3+ huruf sama berturut-turut -> 2 huruf ("goooood" -> "good")
RE_SPACES = re.compile(r"\s+")
# token tawa: wkwk, wakk, wkwkwk, awokawok, haha, hehe, hihi, xixi, lol, lmao
RE_LAUGH = re.compile(r"^(?:w+[ak]*k+[wak]*|a?w+o+k+[awok]*|(?:ha)+h?|(?:he)+h?|(?:hi)+h?|(?:xi)+|lo+l|lmf?ao+)$")


# ---------------------------------------------------------------------------
# Fungsi dasar
# ---------------------------------------------------------------------------
def has_link(text):
    return bool(RE_URL.search(str(text)))


def light_clean(text):
    """Pembersihan ringan untuk embeddings: buang URL, mention, timestamp, emoji. Kalimat tetap utuh."""
    t = html.unescape(str(text))
    t = RE_URL.sub(" ", t)
    t = RE_MENTION.sub(" ", t)
    t = RE_TIMESTAMP.sub(" ", t)
    t = emoji.replace_emoji(t, replace=" ")
    t = RE_REPEAT.sub(r"\1\1", t)
    return RE_SPACES.sub(" ", t).strip()


def detect_language(text):
    """'en', 'id', atau 'other'. Bahasa Melayu ('ms') dianggap 'id' karena sering tertukar."""
    t = light_clean(text)
    if len(t.split()) < 3:
        return "other"  # terlalu pendek untuk dideteksi dengan andal
    try:
        lang = detect(t)
    except LangDetectException:
        return "other"
    if lang == "ms":
        lang = "id"
    return lang if lang in ("en", "id") else "other"


LANG_CACHE_PATH = os.path.join(ROOT, "data", "processed", "lang_cache.csv")


def detect_languages_cached(texts, cache_path=LANG_CACHE_PATH, verbose=True):
    """
    Deteksi bahasa untuk banyak teks, dengan cache di file.
    Run pertama lama (beberapa menit untuk puluhan ribu komentar); run berikutnya hanya membaca file.
    Kunci cache = hash MD5 dari teks, jadi tetap benar walau urutan/jumlah data berubah.
    """
    import hashlib

    texts = [str(t) for t in texts]
    keys = [hashlib.md5(t.encode("utf-8")).hexdigest() for t in texts]
    cache = {}
    if cache_path and os.path.exists(cache_path):
        c = pd.read_csv(cache_path)
        cache = dict(zip(c["key"], c["lang"]))
    missing = {k: t for k, t in zip(keys, texts) if k not in cache}
    if missing:
        if verbose:
            print(f"Deteksi bahasa untuk {len(missing):,} teks baru (sekali saja, hasilnya disimpan)...")
        for k, t in missing.items():
            cache[k] = detect_language(t)
        if cache_path:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            pd.DataFrame({"key": list(cache), "lang": list(cache.values())}).to_csv(cache_path, index=False)
    elif verbose:
        print("Deteksi bahasa: memakai hasil tersimpan (lang_cache.csv)")
    return [cache[k] for k in keys]


@lru_cache(maxsize=200_000)
def _stem_id(word):
    return _STEMMER_ID.stem(word)


# Koreksi kesalahan simplemma yang ditemukan pada data (mis. "playing" -> "playe")
LEMMA_FIX_EN = {"playing": "play", "playe": "play", "buying": "buy", "felt": "feel", "worse": "bad",
                "worst": "bad"}


@lru_cache(maxsize=200_000)
def _lemma_en(word):
    if word in LEMMA_FIX_EN:
        return LEMMA_FIX_EN[word]
    lemma = simplemma.lemmatize(word, lang="en").lower()
    return LEMMA_FIX_EN.get(lemma, lemma)


def tokenize(text):
    return text.split()


def preprocess_text(text, lang, stem=True, remove_stopwords=True, normalize_slang=True):
    """Pembersihan penuh. Mengembalikan string token yang dipisah spasi."""
    t = light_clean(text).lower()                 # case folding
    t = RE_HASHTAG.sub(r"\1", t)                  # #gta6 -> gta6
    t = RE_NON_ALPHA.sub(" ", t)                  # buang tanda baca
    tokens = tokenize(RE_SPACES.sub(" ", t).strip())
    tokens = [tok for tok in tokens if not tok.isdigit() and not RE_LAUGH.match(tok)]  # buang angka & tawa

    if lang == "id":
        if normalize_slang:
            tokens = " ".join(SLANG_ID.get(tok, tok) for tok in tokens).split()  # slang bisa jadi 2 kata
        # "gamenya", "grafisnya" -> "game", "grafis" (kata serapan Inggris sering tidak di-stem Sastrawi)
        tokens = [tok[:-3] if tok.endswith("nya") and len(tok) > 5 else tok for tok in tokens]

    stop = EN_STOPWORDS if lang == "en" else ID_STOPWORDS
    if remove_stopwords:
        tokens = [tok for tok in tokens if tok not in stop]

    if stem:
        tokens = [_lemma_en(tok) if lang == "en" else _stem_id(tok) for tok in tokens]
        if remove_stopwords:  # hasil stem/lemma bisa jadi stopword lagi
            tokens = [tok for tok in tokens if tok not in stop]

    tokens = [tok for tok in tokens if len(tok) > 1]
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# Pipeline untuk satu dataframe
# ---------------------------------------------------------------------------
def run_pipeline(df, text_col="text", min_words=3, drop_links=True, stem=True,
                 normalize_slang=True, languages=("en", "id"), verbose=True):
    """
    Menjalankan seluruh tahap preprocessing dan mencatat jumlah data di setiap tahap
    (tabel ini masuk ke laporan bab Dataset).

    Return: dict {lang: dataframe hasil}, dataframe statistik per tahap
    """
    stats = []

    def log(step, frame, lang="semua"):
        stats.append({"bahasa": lang, "tahap": step, "jumlah": len(frame)})
        if verbose:
            print(f"[{lang:5}] {step:45} {len(frame):>8,}")

    d = df.copy()
    log("data mentah", d)

    d = d[d[text_col].notna() & (d[text_col].astype(str).str.strip() != "")]
    log("buang komentar kosong", d)

    key = d[text_col].astype(str).str.lower().str.strip()
    d = d[~key.duplicated()]
    log("hapus duplikat (teks sama persis)", d)

    if drop_links:
        d = d[~d[text_col].apply(has_link)]
        log("buang komentar berisi link (spam)", d)

    if "lang" not in d.columns:
        d = d.assign(lang=detect_languages_cached(d[text_col].tolist(), verbose=verbose))
    log("deteksi bahasa (semua bahasa)", d)

    results = {}
    for lang in languages:
        part = d[d["lang"] == lang].copy()
        log("filter bahasa", part, lang)

        part["text_light"] = part[text_col].apply(light_clean)
        part["text_clean"] = part[text_col].apply(
            lambda x: preprocess_text(x, lang, stem=stem, normalize_slang=normalize_slang)
        )
        part["n_words"] = part["text_clean"].str.split().str.len().fillna(0).astype(int)

        part = part[part["n_words"] > 0]
        log("buang yang kosong setelah cleaning", part, lang)

        part = part[part["n_words"] >= min_words]
        log(f"filter panjang (>= {min_words} kata setelah cleaning)", part, lang)

        part = part[~part["text_clean"].duplicated()]
        log("hapus duplikat setelah cleaning (data final)", part, lang)

        results[lang] = part.reset_index(drop=True)

    return results, pd.DataFrame(stats)


def preprocess_new_text(text, lang, stem=True, normalize_slang=True):
    """Dipakai Streamlit untuk teks input baru: mengembalikan (text_light, text_clean)."""
    return light_clean(text), preprocess_text(text, lang, stem=stem, normalize_slang=normalize_slang)
