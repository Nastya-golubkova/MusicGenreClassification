"""Clean the Spotify CSV into one row per track with a single macro-genre.

Leakage rules baked in here:
- popularity is listener history, not an acoustic descriptor, so it is dropped;
- track / album / artist names are not model features;
- a track_id that maps to two different macro-genres is removed entirely,
  because the same acoustic vector cannot have two multiclass labels.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.download import RAW_PATH
from src.genres import DROPPED_GENRES, MACRO_GENRES, macro_genre

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "tracks.parquet"
REPORT_PATH = PROJECT_ROOT / "data" / "processed" / "prepare_report.json"

AUDIO_NUMERIC = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "duration_ms",
]
CATEGORICAL = ["key", "mode", "time_signature", "explicit"]
REQUIRED_COLUMNS = ["track_id", "artists", "track_name", "track_genre", *AUDIO_NUMERIC, *CATEGORICAL]

# Columns written to the modelling table. duration_min and the two ratios
# are derived; popularity and names are absent on purpose.
MODEL_NUMERIC = [
    *AUDIO_NUMERIC,
    "duration_min",
    "energy_to_acousticness",
    "rhythmic_intensity",
]
OUTPUT_COLUMNS = ["track_id", "artist_group", "macro_genre", *MODEL_NUMERIC, *CATEGORICAL]


def _first_artist(artists: str) -> str:
    return str(artists).split(";")[0].strip().lower()


def _modal(series: pd.Series):
    modes = series.mode(dropna=True)
    if modes.empty:
        return pd.NA
    return modes.iloc[0]


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    unnamed = [column for column in frame.columns if str(column).startswith("Unnamed")]
    return frame.drop(columns=unnamed)


def prepare(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return the modelling table and a row-count report."""
    missing = [column for column in REQUIRED_COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError(f"Raw file is missing columns: {missing}")

    report: dict = {"n_raw": int(len(raw))}

    known = set(MACRO_GENRES) | set(DROPPED_GENRES)
    unexpected = sorted(set(raw["track_genre"].dropna().unique()) - known)
    if unexpected:
        raise KeyError(
            "These subgenres are neither mapped nor dropped: "
            + ", ".join(unexpected)
        )

    cleaned = raw.dropna(subset=REQUIRED_COLUMNS).copy()
    report["n_dropped_na"] = report["n_raw"] - int(len(cleaned))

    noise_mask = cleaned["track_genre"].isin(DROPPED_GENRES)
    report["n_dropped_noise"] = int(noise_mask.sum())
    report["dropped_genres"] = sorted(DROPPED_GENRES)
    cleaned = cleaned.loc[~noise_mask].copy()

    cleaned["macro_genre"] = cleaned["track_genre"].map(macro_genre)
    if cleaned["macro_genre"].isna().any():
        raise RuntimeError("macro_genre mapping produced nulls after the noise filter.")

    nunique_macro = cleaned.groupby("track_id")["macro_genre"].nunique()
    conflict_ids = set(nunique_macro[nunique_macro > 1].index)
    report["n_conflict_track_ids"] = int(len(conflict_ids))
    report["n_conflict_rows"] = int(cleaned["track_id"].isin(conflict_ids).sum())
    cleaned = cleaned.loc[~cleaned["track_id"].isin(conflict_ids)].copy()

    # macro_genre is constant inside a surviving track_id. Artists can differ
    # only by spelling across duplicate rows, so the first value is enough.
    # Numeric audio fields use the median in case near-duplicate rows disagree.
    aggregated = cleaned.groupby("track_id", as_index=False).agg(
        {
            "artists": "first",
            "macro_genre": "first",
            **{column: "median" for column in AUDIO_NUMERIC},
            **{column: _modal for column in CATEGORICAL},
        }
    )
    report["n_collapsed_duplicate_rows"] = int(len(cleaned) - len(aggregated))

    aggregated["artist_group"] = aggregated["artists"].map(_first_artist)
    empty_artist = aggregated["artist_group"].eq("") | aggregated["artist_group"].isna()
    report["n_dropped_empty_artist"] = int(empty_artist.sum())
    aggregated = aggregated.loc[~empty_artist].copy()

    aggregated["duration_min"] = aggregated["duration_ms"] / 60_000.0
    aggregated["energy_to_acousticness"] = aggregated["energy"] / (aggregated["acousticness"] + 1e-3)
    aggregated["rhythmic_intensity"] = aggregated["danceability"] * aggregated["energy"]

    aggregated["key"] = aggregated["key"].astype(int)
    aggregated["mode"] = aggregated["mode"].astype(int)
    aggregated["time_signature"] = aggregated["time_signature"].astype(int)
    aggregated["explicit"] = aggregated["explicit"].astype(bool)

    table = aggregated[OUTPUT_COLUMNS].reset_index(drop=True)
    report["n_final"] = int(len(table))
    report["class_counts"] = {
        label: int(count)
        for label, count in table["macro_genre"].value_counts().sort_index().items()
    }
    report["n_artist_groups"] = int(table["artist_group"].nunique())
    return table, report


def prepare_and_save(
    raw_path: Path = RAW_PATH,
    processed_path: Path = PROCESSED_PATH,
    report_path: Path = REPORT_PATH,
) -> tuple[pd.DataFrame, dict]:
    raw = load_raw(raw_path)
    table, report = prepare(raw)
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(processed_path, index=False)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Wrote {processed_path}")
    return table, report


if __name__ == "__main__":
    prepare_and_save()
