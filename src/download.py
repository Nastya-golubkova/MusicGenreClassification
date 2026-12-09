"""Download the Spotify tracks table as Parquet.

The author uploaded a CSV, and Hugging Face also publishes an automatic
Parquet conversion. That file is what the dataset viewer serves from the CDN.
The CSV resolve URL is the same table, but it is much slower to fetch.
No Hugging Face token is required: the dataset is public.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

PARQUET_URL = (
    "https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset"
    "/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
    "?download=true"
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "tracks.parquet"


def download_dataset(destination: Path = RAW_PATH, url: str = PARQUET_URL) -> Path:
    """Save the Parquet file if it is not already on disk. Returns the local path."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"Already present: {destination} ({destination.stat().st_size} bytes)")
        return destination

    print(f"Downloading {url}")
    headers = {"User-Agent": "music-genre-baseline"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response, destination.open("wb") as out:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    print(f"Saved {destination} ({destination.stat().st_size} bytes)")
    return destination


if __name__ == "__main__":
    download_dataset()
