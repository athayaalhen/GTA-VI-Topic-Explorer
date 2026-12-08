"""
Langkah 2: ambil komentar dari semua video di data/video_list.csv.

- Hanya komentar utama (top-level), tanpa balasan.
- Hanya komentar yang ditulis pada/setelah tanggal rilis GTA VI (19 Nov 2026).
- Nama/username komentator TIDAK disimpan (etika data).
- Bisa di-resume: kalau kuota habis, jalankan lagi besok; video yang sudah selesai dilewati.

Hasil: data/raw/comments_raw.csv  (+ data/raw/scrape_log.csv untuk laporan)

Contoh:
    python scripts/scrape_comments.py
    python scripts/scrape_comments.py --max-per-video 2000
"""
import argparse
import os
import sys
from datetime import datetime, timezone

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from youtube_api import CommentsDisabled, QuotaExceeded, api_get, load_api_key  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RELEASE_DATE = "2026-11-19T00:00:00Z"
RAW_PATH = os.path.join(ROOT, "data", "raw", "comments_raw.csv")
LOG_PATH = os.path.join(ROOT, "data", "raw", "scrape_log.csv")


def fetch_comments(api_key, video_id, max_comments, order="relevance"):
    """Ambil komentar top-level satu video, halaman demi halaman (100 per halaman)."""
    comments, page_token = [], None
    while len(comments) < max_comments:
        params = {
            "part": "snippet",
            "videoId": video_id,
            "maxResults": 100,
            "order": order,
            "textFormat": "plainText",
        }
        if page_token:
            params["pageToken"] = page_token
        data = api_get("commentThreads", params, api_key)
        for item in data.get("items", []):
            top = item["snippet"]["topLevelComment"]
            sn = top["snippet"]
            comments.append(
                {
                    "comment_id": top["id"],
                    "video_id": video_id,
                    "text": sn.get("textDisplay", ""),
                    "published_at": sn.get("publishedAt", ""),
                    "like_count": sn.get("likeCount", 0),
                    "reply_count": item["snippet"].get("totalReplyCount", 0),
                }
            )
        page_token = data.get("nextPageToken")
        if not page_token:
            break
    return comments[:max_comments]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-list", default=os.path.join(ROOT, "data", "video_list.csv"))
    parser.add_argument("--max-per-video", type=int, default=3000,
                        help="batas komentar per video agar satu video tidak mendominasi")
    parser.add_argument("--order", choices=["relevance", "time"], default="relevance")
    args = parser.parse_args()

    api_key = load_api_key()
    os.makedirs(os.path.dirname(RAW_PATH), exist_ok=True)  # buat data/raw kalau belum ada
    videos = pd.read_csv(args.video_list)
    required = {"video_id", "title", "channel", "video_type"}
    missing = required - set(videos.columns)
    if missing:
        raise SystemExit(f"Kolom berikut wajib ada di video_list.csv: {sorted(missing)}")

    existing = pd.read_csv(RAW_PATH) if os.path.exists(RAW_PATH) else pd.DataFrame()
    log = pd.read_csv(LOG_PATH).to_dict("records") if os.path.exists(LOG_PATH) else []
    # video dianggap selesai kalau sudah tercatat di log (termasuk yang komentarnya dimatikan)
    done = {row["video_id"] for row in log}

    new_rows = []
    try:
        for _, v in videos.iterrows():
            vid = v["video_id"]
            if vid in done:
                print(f"[skip] {vid} sudah di-scrape")
                continue
            started = datetime.now(timezone.utc).isoformat(timespec="seconds")
            try:
                rows = fetch_comments(api_key, vid, args.max_per_video, args.order)
                status = "ok"
            except CommentsDisabled:
                rows, status = [], "comments_disabled"
            n_all = len(rows)
            rows = [r for r in rows if r["published_at"] >= RELEASE_DATE]
            for r in rows:
                r.update(
                    video_title=v["title"],
                    channel=v["channel"],
                    video_type=v["video_type"],
                    scraped_at=started,
                )
            new_rows.extend(rows)
            log.append({"video_id": vid, "title": v["title"], "channel": v["channel"],
                        "video_type": v["video_type"], "status": status, "fetched": n_all,
                        "kept_after_release": len(rows), "scraped_at": started})
            print(f"[ok] {vid} | {v['channel'][:25]:25} | ambil {n_all:5} | simpan {len(rows):5}")
    except QuotaExceeded:
        print("\n!! Kuota API habis. Progres disimpan. Jalankan lagi besok untuk melanjutkan.")
    finally:
        combined = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
        if not combined.empty:
            combined = combined.drop_duplicates("comment_id")
            combined.to_csv(RAW_PATH, index=False)
        pd.DataFrame(log).to_csv(LOG_PATH, index=False)
        print(f"\nTotal komentar tersimpan: {len(combined):,} -> {RAW_PATH}")
        if not combined.empty:
            print(combined.groupby("video_type").size().rename("jumlah").to_string())
            print(f"Rentang tanggal komentar: {combined['published_at'].min()} s/d {combined['published_at'].max()}")


if __name__ == "__main__":
    main()
