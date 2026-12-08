"""
Langkah 1: cari kandidat video GTA VI yang diunggah SETELAH rilis (19 Nov 2026).

Hasil: data/video_candidates.csv
Setelah itu, buka file tersebut, pilih video yang relevan, isi kolom `video_type`
(review / gameplay / indonesia / news / lainnya), lalu simpan sebagai data/video_list.csv.

Contoh:
    python scripts/find_videos.py
    python scripts/find_videos.py --per-query 25 --min-comments 300
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from youtube_api import api_get, load_api_key  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RELEASE_DATE = "2026-11-19T00:00:00Z"

# Setiap query = 100 unit kuota. 10 query = 1.000 unit (aman, kuota harian 10.000).
DEFAULT_QUERIES = [
    # (query, relevanceLanguage, video_type tebakan awal)
    ("GTA 6 review", "en", "review"),
    ("GTA VI review", "en", "review"),
    ("GTA 6 gameplay walkthrough", "en", "gameplay"),
    ("GTA 6 performance PS5", "en", "review"),
    ("GTA 6 ending", "en", "gameplay"),
    ("GTA 6 bahasa indonesia", "id", "indonesia"),
    ("review GTA 6 indonesia", "id", "indonesia"),
    ("main GTA 6", "id", "indonesia"),
    ("GTA 6 gameplay indonesia", "id", "indonesia"),
    ("GTA 6 harga", "id", "indonesia"),
]


def search_videos(api_key, query, lang, per_query):
    data = api_get(
        "search",
        {
            "part": "snippet",
            "q": query,
            "type": "video",
            "publishedAfter": RELEASE_DATE,
            "relevanceLanguage": lang,
            "order": "relevance",
            "maxResults": min(per_query, 50),
        },
        api_key,
    )
    return [item["id"]["videoId"] for item in data.get("items", [])]


def video_details(api_key, video_ids):
    rows = []
    for i in range(0, len(video_ids), 50):
        chunk = video_ids[i : i + 50]
        data = api_get(
            "videos",
            {"part": "snippet,statistics", "id": ",".join(chunk), "maxResults": 50},
            api_key,
        )
        for item in data.get("items", []):
            sn, st = item["snippet"], item.get("statistics", {})
            rows.append(
                {
                    "video_id": item["id"],
                    "title": sn.get("title", ""),
                    "channel": sn.get("channelTitle", ""),
                    "published_at": sn.get("publishedAt", ""),
                    "default_language": sn.get("defaultAudioLanguage", sn.get("defaultLanguage", "")),
                    "view_count": int(st.get("viewCount", 0)),
                    "comment_count": int(st.get("commentCount", 0)) if "commentCount" in st else 0,
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-query", type=int, default=25, help="video per query (maks 50)")
    parser.add_argument("--min-comments", type=int, default=200, help="buang video dengan komentar sedikit")
    args = parser.parse_args()

    api_key = load_api_key()
    found = {}
    for query, lang, vtype in DEFAULT_QUERIES:
        ids = search_videos(api_key, query, lang, args.per_query)
        print(f"[search] {query!r}: {len(ids)} video")
        for vid in ids:
            found.setdefault(vid, {"query": query, "video_type": vtype})

    details = video_details(api_key, list(found))
    df = pd.DataFrame(details)
    df["query"] = df["video_id"].map(lambda v: found[v]["query"])
    df["video_type"] = df["video_id"].map(lambda v: found[v]["video_type"])
    df = df[df["published_at"] >= RELEASE_DATE]
    df = df[df["comment_count"] >= args.min_comments]
    df = df.sort_values("comment_count", ascending=False)

    out = os.path.join(ROOT, "data", "video_candidates.csv")
    df.to_csv(out, index=False)
    print(f"\n{len(df)} kandidat video disimpan ke {out}")
    print(f"Total komentar (perkiraan dari statistik video): {df['comment_count'].sum():,}")
    print(
        "\nLANGKAH BERIKUTNYA: buka file itu, hapus video yang tidak relevan, cek kolom video_type, "
        "lalu simpan sebagai data/video_list.csv"
    )


if __name__ == "__main__":
    main()
