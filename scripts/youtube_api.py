"""
Helper kecil untuk memanggil YouTube Data API v3 tanpa library tambahan selain `requests`.

Biaya kuota (kuota default 10.000 unit/hari):
- search.list        = 100 unit per panggilan
- videos.list        = 1 unit per panggilan (maks 50 video sekaligus)
- commentThreads.list = 1 unit per panggilan (maks 100 komentar per halaman)
Jadi 30.000 komentar hanya butuh sekitar 300 unit.
"""
import os
import time

import requests

BASE_URL = "https://www.googleapis.com/youtube/v3"


class QuotaExceeded(Exception):
    """Kuota harian API habis. Lanjutkan besok (script bisa di-resume)."""


class CommentsDisabled(Exception):
    """Komentar pada video ini dimatikan oleh pemilik channel."""


def load_api_key():
    """Ambil API key dari environment variable YT_API_KEY atau file .env di root project."""
    key = os.environ.get("YT_API_KEY")
    if key:
        return key.strip()
    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if os.path.exists(env_path):
        with open(env_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("YT_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError(
        "API key tidak ditemukan. Buat file .env berisi baris: YT_API_KEY=xxxxx "
        "atau set environment variable YT_API_KEY."
    )


def api_get(endpoint, params, api_key, max_retries=3):
    """GET ke endpoint API dengan retry sederhana untuk error sementara."""
    params = dict(params)
    params["key"] = api_key
    for attempt in range(max_retries):
        resp = requests.get(f"{BASE_URL}/{endpoint}", params=params, timeout=30)
        if resp.status_code == 200:
            return resp.json()

        reason = ""
        try:
            errors = resp.json().get("error", {}).get("errors", [])
            if errors:
                reason = errors[0].get("reason", "")
        except ValueError:
            pass

        if reason in ("quotaExceeded", "dailyLimitExceeded"):
            raise QuotaExceeded(reason)
        if reason == "commentsDisabled":
            raise CommentsDisabled(params.get("videoId", ""))
        if resp.status_code in (500, 502, 503, 504) or reason in ("rateLimitExceeded", "backendError"):
            time.sleep(2 ** attempt)
            continue
        raise RuntimeError(f"API error {resp.status_code} ({reason}): {resp.text[:300]}")
    raise RuntimeError(f"Gagal setelah {max_retries} percobaan: {endpoint}")
