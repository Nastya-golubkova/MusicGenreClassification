"""Follow-up checks on the acoustic-genre baseline.

Same features and StratifiedGroupKFold-by-artist as the notebook.
The metric is macro ROC-AUC. Writes tables under data/processed/.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.genres import MACRO_GENRES, MACRO_ORDER
from src.prepare import MODEL_NUMERIC, PROCESSED_PATH, RAW_PATH

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "data" / "processed"

NUMERIC = [*MODEL_NUMERIC, "mode"]
CATEGORICAL = ["key", "time_signature", "explicit"]
WORLD_SPLIT = {
    "reggae": "reggae_family",
    "dancehall": "reggae_family",
    "ska": "reggae_family",
    "indian": "south_asian",
    "iranian": "south_asian",
    "afrobeat": "afrobeat",
}


def _frame(tracks: pd.DataFrame) -> pd.DataFrame:
    frame = tracks[NUMERIC + CATEGORICAL].copy()
    frame["explicit"] = frame["explicit"].astype(int)
    return frame


def _preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL,
            ),
        ]
    )


def _forest() -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", _preprocessor()),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=16,
                    min_samples_leaf=5,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=0,
                ),
            ),
        ]
    )


def _boosting() -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", _preprocessor()),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_iter=200,
                    learning_rate=0.1,
                    max_depth=6,
                    class_weight="balanced",
                    random_state=0,
                ),
            ),
        ]
    )


def _aligned_proba(model: Pipeline, frame: pd.DataFrame, labels: list[str]) -> np.ndarray:
    proba = model.predict_proba(frame)
    classes = list(model.named_steps["model"].classes_)
    order = [classes.index(label) for label in labels]
    return proba[:, order]


def _macro_auc(y_true: np.ndarray, proba: np.ndarray, labels: list[str]) -> float:
    y_bin = (y_true[:, None] == np.array(labels)[None, :]).astype(int)
    return float(roc_auc_score(y_bin, proba, average="macro"))


def _per_class_auc(y_true: np.ndarray, proba: np.ndarray, labels: list[str]) -> dict[str, float]:
    y_bin = (y_true[:, None] == np.array(labels)[None, :]).astype(int)
    scores = roc_auc_score(y_bin, proba, average=None)
    return {label: float(score) for label, score in zip(labels, scores)}


def cross_validate(tracks: pd.DataFrame, labels: list[str], builder) -> dict[str, float]:
    frame = _frame(tracks)
    y = tracks["macro_genre"].astype(str).to_numpy()
    groups = tracks["artist_group"].to_numpy()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    fold_macro = []
    per_class = []
    for train_idx, test_idx in splitter.split(frame, y, groups):
        leaked = set(groups[train_idx]) & set(groups[test_idx])
        if leaked:
            raise RuntimeError(f"Artist leakage: {len(leaked)} groups")
        model = builder()
        model.fit(frame.iloc[train_idx], y[train_idx])
        proba = _aligned_proba(model, frame.iloc[test_idx], labels)
        fold_macro.append(_macro_auc(y[test_idx], proba, labels))
        per_class.append(_per_class_auc(y[test_idx], proba, labels))
    per = pd.DataFrame(per_class)
    return {
        "n_tracks": int(len(tracks)),
        "n_classes": int(len(labels)),
        "macro_roc_auc_mean": float(np.mean(fold_macro)),
        "macro_roc_auc_std": float(np.std(fold_macro, ddof=1)),
        "per_class_mean": {label: float(per[label].mean()) for label in labels},
    }


def pop_world_errors(tracks: pd.DataFrame) -> pd.DataFrame:
    """Where fold 5 sends true pop and world rows."""
    labels = list(MACRO_ORDER)
    frame = _frame(tracks)
    y = tracks["macro_genre"].astype(str).to_numpy()
    groups = tracks["artist_group"].to_numpy()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    train_idx, test_idx = list(splitter.split(frame, y, groups))[-1]
    model = _forest()
    model.fit(frame.iloc[train_idx], y[train_idx])
    predicted = model.predict(frame.iloc[test_idx])
    proba = _aligned_proba(model, frame.iloc[test_idx], labels)
    y_test = y[test_idx]
    matrix = confusion_matrix(y_test, predicted, labels=labels, normalize="true")
    rows = []
    for source in ("pop", "world"):
        row = matrix[labels.index(source)]
        for target, share in zip(labels, row):
            rows.append(
                {
                    "true": source,
                    "predicted": target,
                    "row_share": float(share),
                    "ovr_roc_auc": _per_class_auc(y_test, proba, labels)[source],
                }
            )
    return pd.DataFrame(rows)


def world_subgenre(raw_path: Path = RAW_PATH) -> pd.Series:
    raw = pd.read_parquet(raw_path, columns=["track_id", "track_genre"])
    world_labels = {sub for sub, macro in MACRO_GENRES.items() if macro == "world"}
    raw = raw.loc[raw["track_genre"].isin(world_labels)]
    return raw.groupby("track_id")["track_genre"].agg(lambda values: values.mode().iloc[0])


def split_world(tracks: pd.DataFrame, subgenre: pd.Series) -> tuple[pd.DataFrame, dict]:
    """Replace world with three acoustic families. Drop world-music and mixed families."""
    table = tracks.copy()
    is_world = table["macro_genre"].eq("world")
    mapped = table.loc[is_world, "track_id"].map(subgenre).map(WORLD_SPLIT)
    report = {
        "n_world": int(is_world.sum()),
        "n_world_music_dropped": int(mapped.isna().sum()),
    }
    table.loc[is_world, "macro_genre"] = mapped.to_numpy()
    # A track whose raw subgenres fall in two families was collapsed to one mode
    # above; mixed track_ids are those whose raw world rows span two split labels.
    raw = pd.read_parquet(RAW_PATH, columns=["track_id", "track_genre"])
    raw = raw.loc[raw["track_genre"].isin(WORLD_SPLIT)]
    raw["split"] = raw["track_genre"].map(WORLD_SPLIT)
    nunique = raw.groupby("track_id")["split"].nunique()
    mixed = set(nunique[nunique > 1].index)
    mixed_mask = table["track_id"].isin(mixed)
    report["n_mixed_family_dropped"] = int(mixed_mask.sum())
    table = table.loc[~mixed_mask & table["macro_genre"].notna()].copy()
    report["n_final"] = int(len(table))
    report["class_counts"] = {
        label: int(count)
        for label, count in table["macro_genre"].value_counts().sort_index().items()
    }
    return table, report


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tracks = pd.read_parquet(PROCESSED_PATH)
    tracks["macro_genre"] = tracks["macro_genre"].astype(str)

    errors = pop_world_errors(tracks)
    errors.to_csv(OUT_DIR / "pop_world_errors.csv", index=False)
    print("POP/WORLD fold-5 row shares")
    print(errors.to_string(index=False))

    labels_no_world = [label for label in MACRO_ORDER if label != "world"]
    without = cross_validate(tracks.loc[tracks["macro_genre"] != "world"].copy(), labels_no_world, _forest)
    print("WITHOUT WORLD", json.dumps({k: v for k, v in without.items() if k != "per_class_mean"}))

    subgenre = world_subgenre()
    split_table, split_report = split_world(tracks, subgenre)
    split_labels = labels_no_world + ["reggae_family", "south_asian", "afrobeat"]
    split_scores = cross_validate(split_table, split_labels, _forest)
    print("SPLIT WORLD", json.dumps(split_report))
    print("SPLIT SCORES", json.dumps({k: v for k, v in split_scores.items() if k != "per_class_mean"}))

    trio_labels = ["pop", "rock_metal", "electronic"]
    trio = tracks.loc[tracks["macro_genre"].isin(trio_labels)].copy()
    trio_scores = cross_validate(trio, trio_labels, _forest)
    print("TRIO", json.dumps(trio_scores))

    boosting = cross_validate(tracks, list(MACRO_ORDER), _boosting)
    print("HGB", json.dumps({k: v for k, v in boosting.items() if k != "per_class_mean"}))
    print("HGB per class", json.dumps(boosting["per_class_mean"]))

    summary = {
        "forest_9class_reference_macro_auc": 0.838,
        "without_world": without,
        "split_world_report": split_report,
        "split_world": split_scores,
        "pop_rock_electronic": trio_scores,
        "hist_gradient_boosting": boosting,
    }
    (OUT_DIR / "improvement_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote {OUT_DIR / 'improvement_summary.json'}")


if __name__ == "__main__":
    main()
