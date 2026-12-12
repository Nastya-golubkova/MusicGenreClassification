from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from src.genres import MACRO_GENRES, MACRO_ORDER
from src.prepare import (
    AUDIO_NUMERIC,
    CATEGORICAL as RAW_CATEGORICAL,
    MODEL_NUMERIC,
    PROCESSED_PATH,
    RAW_PATH,
)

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

    table = tracks.copy()
    is_world = table["macro_genre"].eq("world")
    mapped = table.loc[is_world, "track_id"].map(subgenre).map(WORLD_SPLIT)
    report = {
        "n_world": int(is_world.sum()),
        "n_world_music_dropped": int(mapped.isna().sum()),
    }
    table.loc[is_world, "macro_genre"] = mapped.to_numpy()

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

# Additional analysis
METRICS = ["macro_f1", "macro_roc_auc", "accuracy", "top2_accuracy"]
ANALYSIS_DIR = OUT_DIR / "additional_analysis"


def _pca_rules(eigenvalues: np.ndarray, condition_limit: float = 10.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use covariance eigenvalues, not singular values, for condition number.

    Broken stick retains a leading sequence and may legitimately return zero.
    Kaiser uses the mean eigenvalue (one for a correlation matrix).
    """
    values = np.asarray(eigenvalues, dtype=float)
    if not np.isfinite(condition_limit) or condition_limit < 1:
        raise ValueError("condition_limit must be finite and at least 1.")
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected finite, non-negative eigenvalues.")
    values = np.sort(values)[::-1]
    if values.sum() <= 0:
        raise ValueError("PCA requires at least one non-constant feature.")
    p = len(values)
    fractions = values / values.sum()
    broken = np.cumsum((1.0 / np.arange(1, p + 1))[::-1])[::-1] / p
    passed = fractions >= broken
    broken_k = int(np.flatnonzero(~passed)[0]) if not passed.all() else p
    counts = {
        "kaiser": int(np.sum(values >= values.mean())),
        "broken_stick": broken_k,
        "condition_number": int(np.sum(values >= values[0] / condition_limit)),
    }
    spectrum = pd.DataFrame({
        "component": np.arange(1, p + 1),
        "eigenvalue": values,
        "explained_variance_ratio": fractions,
        "cumulative_variance": np.cumsum(fractions),
        "broken_stick_threshold": broken,
    })
    dimensions = pd.DataFrame([
        {"rule": rule, "n_components": k, "retained_variance": float(fractions[:k].sum())}
        for rule, k in counts.items()
    ])
    return spectrum, dimensions


def pca_dimension(tracks: pd.DataFrame, *, include_categorical: bool = False,
                  condition_limit: float = 10.0) -> dict:
    """Descriptive PCA of original attributes; no target or identifiers included.

    Default: 10 continuous audio/structural descriptors. Optional: also encode the
    four original categorical attributes with drop-first one-hot encoding.
    Engineered interactions and the duplicate duration_min are deliberately
    excluded. Constant columns are reported and removed. This whole-table EDA
    result must not be used to fit a predictive model before cross-validation.
    """
    columns = list(AUDIO_NUMERIC) + (list(RAW_CATEGORICAL) if include_categorical else [])
    frame = tracks[columns].copy()
    if len(frame) < 2 or frame.isna().any().any():
        raise ValueError("PCA needs at least two rows and no missing attributes.")
    if include_categorical:
        frame = pd.get_dummies(frame, columns=RAW_CATEGORICAL, drop_first=True, dtype=float)
    frame = frame.astype(float)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("PCA attributes must be finite.")
    constant = list(frame.columns[frame.nunique() <= 1])
    frame = frame.drop(columns=constant)
    if frame.empty:
        raise ValueError("All PCA attributes are constant.")
    standardized = StandardScaler().fit_transform(frame)
    pca = PCA(svd_solver="full").fit(standardized)
    # StandardScaler uses ddof=0; PCA uses ddof=1. Convert to correlation roots.
    eigenvalues = pca.explained_variance_ * (len(frame) - 1) / len(frame)
    eigenvalues = np.pad(eigenvalues, (0, frame.shape[1] - len(eigenvalues)))
    spectrum, dimensions = _pca_rules(eigenvalues, condition_limit)
    loadings = pd.DataFrame(pca.components_.T, index=frame.columns,
                            columns=[f"PC{i + 1}" for i in range(len(pca.components_))])
    return {"spectrum": spectrum, "dimensions": dimensions, "loadings": loadings,
            "metadata": {"n_tracks": len(frame), "n_encoded_features": frame.shape[1],
                         "features": columns, "dropped_constant_columns": constant,
                         "include_categorical": include_categorical,
                         "condition_limit": condition_limit}}


class _RulePCA(TransformerMixin, BaseEstimator):
    """Choose PCA size during fit on the training fold only."""

    def __init__(self, rule="kaiser", condition_limit=10.0):
        self.rule = rule
        self.condition_limit = condition_limit

    def fit(self, X, y=None):
        self.pca_ = PCA(svd_solver="full").fit(X)
        values = np.pad(self.pca_.explained_variance_,
                        (0, X.shape[1] - len(self.pca_.explained_variance_)))
        _, dimensions = _pca_rules(values, self.condition_limit)
        selected = dimensions.set_index("rule")["n_components"].to_dict()
        if self.rule not in selected:
            raise ValueError(f"Unknown PCA rule: {self.rule}")
        self.raw_n_components_ = int(selected[self.rule])
        # A classifier cannot take zero columns. Keep one only for prediction;
        # retain the raw zero estimate explicitly in the returned fold table.
        self.n_components_ = max(1, self.raw_n_components_)
        return self

    def transform(self, X):
        return self.pca_.transform(X)[:, :self.n_components_]


def _analysis_splits(tracks: pd.DataFrame, n_splits: int = 5) -> tuple[list[str], list]:
    """Reuse the original first-artist protocol; do not claim all-artist isolation."""
    if tracks[["macro_genre", "artist_group"]].isna().any().any():
        raise ValueError("Targets and artist groups must not be missing.")
    y = tracks["macro_genre"].astype(str).to_numpy()
    observed = set(y)
    unknown = observed - set(MACRO_ORDER)
    if unknown or len(observed) < 3:
        raise ValueError("Additional analysis expects at least three original macro-genres.")
    labels = [label for label in MACRO_ORDER if label in observed]
    groups = tracks["artist_group"].to_numpy()
    if pd.Series(groups).nunique() < n_splits:
        raise ValueError("Not enough artist groups for the requested number of folds.")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
    splits = list(splitter.split(tracks, y, groups))
    for fold, (train, test) in enumerate(splits, 1):
        if set(groups[train]) & set(groups[test]):
            raise RuntimeError(f"Artist group overlap in fold {fold}.")
        if set(y[train]) != observed or set(y[test]) != observed:
            raise ValueError(f"Fold {fold} is missing classes. Reduce n_splits or revise grouping.")
    return labels, splits


def _scores(y_true, predicted, proba, labels) -> dict[str, float]:
    top = np.asarray(labels)[np.argsort(-proba, axis=1, kind="stable")[:, :2]]
    return {
        "macro_f1": float(f1_score(y_true, predicted, labels=labels, average="macro", zero_division=0)),
        "macro_roc_auc": _macro_auc(np.asarray(y_true), proba, labels),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "top2_accuracy": float(np.mean(np.any(top == np.asarray(y_true)[:, None], axis=1))),
    }


def summarize_scores(fold_scores: pd.DataFrame, by=("model",)) -> pd.DataFrame:
    """Mean and sample standard deviation; timing includes tuning when enabled."""
    columns = [c for c in [*METRICS, "fit_seconds", "predict_seconds"] if c in fold_scores]
    summary = fold_scores.groupby(list(by), sort=False)[columns].agg(["mean", "std"])
    summary.columns = [f"{name}_{stat}" for name, stat in summary.columns]
    return summary.reset_index().sort_values("macro_f1_mean", ascending=False).reset_index(drop=True)


def pca_logistic_comparison(tracks: pd.DataFrame, *, n_splits: int = 5) -> dict:
    """Compare LR on the same 10 audio attributes, with and without fold-fitted PCA."""
    labels, splits = _analysis_splits(tracks, n_splits)
    frame = tracks[AUDIO_NUMERIC]
    y = tracks["macro_genre"].astype(str).to_numpy()
    rows = []
    for fold, (train, test) in enumerate(splits, 1):
        for rule in (None, "kaiser", "broken_stick", "condition_number"):
            steps = [("scale", StandardScaler())]
            if rule:
                steps.append(("pca", _RulePCA(rule=rule)))
            steps.append(("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=0)))
            model = Pipeline(steps)
            started = perf_counter()
            model.fit(frame.iloc[train], y[train])
            elapsed = perf_counter() - started
            proba = _aligned_proba(model, frame.iloc[test], labels)
            predicted = model.predict(frame.iloc[test])
            rows.append({"model": f"logistic_audio_{rule or 'all'}", "fold": fold,
                         **_scores(y[test], predicted, proba, labels), "fit_seconds": elapsed,
                         "raw_n_components": model.named_steps["pca"].raw_n_components_ if rule else len(AUDIO_NUMERIC),
                         "n_components": model.named_steps["pca"].n_components_ if rule else len(AUDIO_NUMERIC)})
        print(f"PCA/LR: fold {fold}/{n_splits}", flush=True)
    scores = pd.DataFrame(rows)
    return {"fold_scores": scores, "summary": summarize_scores(scores)}


def single_feature_classifiers(tracks: pd.DataFrame, *, n_splits: int = 5) -> dict:
    """Each original attribute independently; categorical dummies count as one attribute."""
    labels, splits = _analysis_splits(tracks, n_splits)
    y = tracks["macro_genre"].astype(str).to_numpy()
    rows = []
    for feature in [None, *AUDIO_NUMERIC, *RAW_CATEGORICAL]:
        frame = tracks[[feature]] if feature else pd.DataFrame({"constant": np.zeros(len(tracks))})
        if feature in RAW_CATEGORICAL:
            preprocess = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        else:
            preprocess = StandardScaler()
        candidates = {"dummy_prior": DummyClassifier(strategy="prior")} if feature is None else {
            "logistic_regression": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=0),
            "small_tree": DecisionTreeClassifier(max_depth=3, min_samples_leaf=5,
                                                  class_weight="balanced", random_state=0),
        }
        for fold, (train, test) in enumerate(splits, 1):
            for name, estimator in candidates.items():
                model = Pipeline([("preprocess", clone(preprocess)), ("model", clone(estimator))])
                started = perf_counter()
                model.fit(frame.iloc[train], y[train])
                elapsed = perf_counter() - started
                proba = _aligned_proba(model, frame.iloc[test], labels)
                predicted = model.predict(frame.iloc[test])
                rows.append({"feature": feature or "(no features)", "model": name, "fold": fold,
                             **_scores(y[test], predicted, proba, labels), "fit_seconds": elapsed})
        print(f"Single feature: {feature or 'dummy'}", flush=True)
    scores = pd.DataFrame(rows)
    return {"fold_scores": scores, "summary": summarize_scores(scores, by=("feature", "model"))}


def model_comparison(tracks: pd.DataFrame, *, n_splits: int = 5, tune: bool = False,
                     inner_splits: int = 3) -> dict:
    """Evaluate three existing methods on identical outer folds.

    Optional small grid search uses group-disjoint inner folds and Macro F1.
    HistGradientBoosting's implicit random early-stopping split is disabled in
    this new experiment. The original _boosting() and its results are preserved.
    Tuning time is included in fit_seconds. OOF rows follow input row order.
    """
    logistic = Pipeline([("preprocess", _preprocessor()),
                         ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=0))])
    boosting = _boosting().set_params(model__early_stopping=False)
    candidates = {
        "logistic_regression": (logistic, {"model__C": [0.1, 1.0, 10.0]}),
        "random_forest": (_forest(), {"model__max_depth": [12, 16, None]}),
        "hist_gradient_boosting": (boosting, {"model__max_depth": [4, 6, 8]}),
    }
    result = _evaluate_model_candidates(tracks, candidates, n_splits=n_splits,
                                        tune=tune, inner_splits=inner_splits)
    result["metadata"]["hgb_early_stopping"] = False
    return result


class _BalancedClassifier(ClassifierMixin, BaseEstimator):
    """Encode genre labels and compute balanced weights on each fit's rows."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        self.label_encoder_ = LabelEncoder().fit(y)
        self.classes_ = self.label_encoder_.classes_
        encoded = self.label_encoder_.transform(y)
        weights = compute_sample_weight("balanced", encoded)
        self.estimator_ = clone(self.estimator).fit(X, encoded, sample_weight=weights)
        return self

    def predict(self, X):
        encoded = np.asarray(self.estimator_.predict(X), dtype=int).ravel()
        return self.label_encoder_.inverse_transform(encoded)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


def _balanced_candidate(estimator, grid: dict) -> tuple[Pipeline, dict]:
    pipeline = Pipeline([("preprocess", _preprocessor().set_output(transform="pandas")),
                         ("model", _BalancedClassifier(estimator))])
    return pipeline, {f"model__estimator__{parameter}": values for parameter, values in grid.items()}


def _mlp_spec(max_iter: int) -> tuple:
    from sklearn.neural_network import MLPClassifier

    return (
        MLPClassifier(max_iter=max_iter, batch_size=256, tol=1e-3, n_iter_no_change=8,
                      early_stopping=False, random_state=0),
        {"hidden_layer_sizes": [(64,), (128,), (64, 32)]},
    )


def extended_model_comparison(tracks: pd.DataFrame, *, n_splits: int = 5,
                              inner_splits: int = 3, threads: int = 4) -> dict:
    """Tune CatBoost, LightGBM, XGBoost and an MLP on the original outer folds."""
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from threadpoolctl import threadpool_limits
    from xgboost import XGBClassifier

    estimators = {
        "catboost": (
            CatBoostClassifier(iterations=120, learning_rate=0.1, loss_function="MultiClass",
                               thread_count=threads, random_seed=0, verbose=False,
                               allow_writing_files=False),
            {"depth": [4, 6, 8]},
        ),
        "lightgbm": (
            LGBMClassifier(n_estimators=120, learning_rate=0.1, objective="multiclass",
                           n_jobs=threads, random_state=0, verbosity=-1),
            {"num_leaves": [15, 31, 63]},
        ),
        "xgboost": (
            XGBClassifier(n_estimators=120, learning_rate=0.1, objective="multi:softprob",
                          n_jobs=threads, random_state=0, tree_method="hist", verbosity=0),
            {"max_depth": [4, 6, 8]},
        ),
        "mlp": _mlp_spec(100),
    }
    candidates = {name: _balanced_candidate(*spec) for name, spec in estimators.items()}
    with threadpool_limits(limits=threads, user_api="blas"):
        result = _evaluate_model_candidates(tracks, candidates, n_splits=n_splits,
                                            tune=True, inner_splits=inner_splits)
    result["metadata"]["estimator_versions"] = {
        package: version(package) for package in ("catboost", "lightgbm", "xgboost", "scikit-learn")
    }
    result["metadata"]["threads"] = threads
    return result


def mlp_training_budget(tracks: pd.DataFrame, *, max_iter: int = 250, n_splits: int = 5,
                        inner_splits: int = 3, threads: int = 4) -> dict:
    """Re-tune the original MLP architectures with a larger epoch limit."""
    from threadpoolctl import threadpool_limits

    candidates = {f"mlp_{max_iter}": _balanced_candidate(*_mlp_spec(max_iter))}
    with threadpool_limits(limits=threads, user_api="blas"):
        result = _evaluate_model_candidates(tracks, candidates, n_splits=n_splits,
                                            tune=True, inner_splits=inner_splits,
                                            record_mlp_epochs=True)
    result["metadata"].update(mlp_max_iter=max_iter, threads=threads)
    return result


def _evaluate_model_candidates(tracks: pd.DataFrame, candidates: dict, *,
                               n_splits: int, tune: bool, inner_splits: int,
                               record_mlp_epochs: bool = False) -> dict:
    labels, splits = _analysis_splits(tracks, n_splits)
    frame = _frame(tracks)
    y = tracks["macro_genre"].astype(str).to_numpy()
    rows, params, oof_tables, reports, matrices = [], [], [], [], []
    predictions = {name: np.empty(len(tracks), dtype=object) for name in candidates}
    probabilities = {name: np.empty((len(tracks), len(labels))) for name in candidates}
    fold_ids = np.zeros(len(tracks), dtype=int)
    scorer = make_scorer(f1_score, labels=labels, average="macro", zero_division=0)
    for fold, (train, test) in enumerate(splits, 1):
        fold_ids[test] = fold
        inner = _analysis_splits(tracks.iloc[train], inner_splits)[1] if tune else None
        for name, (template, grid) in candidates.items():
            started = perf_counter()
            if tune:
                search = GridSearchCV(clone(template), grid, scoring=scorer, cv=inner,
                                      n_jobs=1, refit=True, error_score="raise")
                search.fit(frame.iloc[train], y[train])
                model = search.best_estimator_
                params.append({"model": name, "fold": fold, "best_params": json.dumps(search.best_params_),
                               "inner_macro_f1": float(search.best_score_)})
            else:
                model = clone(template).fit(frame.iloc[train], y[train])
            fit_seconds = perf_counter() - started
            started = perf_counter()
            predicted = model.predict(frame.iloc[test])
            proba = _aligned_proba(model, frame.iloc[test], labels)
            predict_seconds = perf_counter() - started
            predictions[name][test] = predicted
            probabilities[name][test] = proba
            rows.append({"model": name, "fold": fold,
                         **_scores(y[test], predicted, proba, labels),
                         "fit_seconds": fit_seconds, "predict_seconds": predict_seconds})
            if record_mlp_epochs:
                mlp = model.named_steps["model"].estimator_
                rows[-1]["epochs"] = int(mlp.n_iter_)
                rows[-1]["final_training_loss"] = float(mlp.loss_)
            print(f"Models: fold {fold}/{n_splits}, {name}, Macro F1={rows[-1]['macro_f1']:.3f}", flush=True)
    for name in candidates:
        predicted, proba = predictions[name], probabilities[name]
        oof = tracks[["track_id", "artist_group", "macro_genre"]].copy().reset_index(drop=True)
        oof = oof.rename(columns={"macro_genre": "true"})
        oof["row_position"], oof["fold"], oof["model"] = np.arange(len(tracks)), fold_ids, name
        oof["predicted"] = predicted
        oof["confidence"] = proba.max(axis=1)
        for j, label in enumerate(labels):
            oof[f"proba_{label}"] = proba[:, j]
        oof_tables.append(oof)
        report = classification_report(y, predicted, labels=labels, output_dict=True, zero_division=0)
        for label in labels:
            reports.append({"model": name, "class": label, **report[label]})
        matrix = confusion_matrix(y, predicted, labels=labels)
        for i, source in enumerate(labels):
            for j, target in enumerate(labels):
                matrices.append({"model": name, "true": source, "predicted": target,
                                 "count": int(matrix[i, j]), "row_share": float(matrix[i, j] / matrix[i].sum())})
    scores = pd.DataFrame(rows)
    return {"fold_scores": scores, "summary": summarize_scores(scores),
            "best_params": pd.DataFrame(params, columns=["model", "fold", "best_params", "inner_macro_f1"]),
            "oof_predictions": pd.concat(oof_tables, ignore_index=True),
            "per_class": pd.DataFrame(reports), "confusion": pd.DataFrame(matrices),
            "metadata": {"n_tracks": len(tracks), "labels": labels, "n_splits": n_splits,
                         "tuned": tune, "inner_splits": inner_splits if tune else None,
                         "random_state": 0, "grouping": "first_artist_only",
                         "features": NUMERIC + CATEGORICAL}}


def save_analysis(result: dict, directory: Path) -> None:
    """Save computed tables outside the original experiment outputs."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, value in result.items():
        if isinstance(value, pd.DataFrame):
            value.to_csv(directory / f"{name}.csv", index=name == "loadings")
        elif isinstance(value, dict):
            (directory / f"{name}.json").write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    environment = {package: version(package) for package in ("numpy", "pandas", "scikit-learn")}
    (directory / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")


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
    import argparse

    parser = argparse.ArgumentParser(description="Original genre experiments and additional coursework analysis.")
    parser.add_argument("--analysis", choices=["legacy", "pca", "single-feature", "models", "all"], default="legacy",
                        help="Default legacy preserves the original experiments. Other modes run independently.")
    parser.add_argument("--input", type=Path, default=PROCESSED_PATH,
                        help="Prepared parquet, used by the additional analysis modes.")
    parser.add_argument("--output-dir", type=Path, default=ANALYSIS_DIR)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=3)
    parser.add_argument("--tune", action="store_true", help="Use nested group CV for model hyperparameter search.")
    args = parser.parse_args()
    if args.analysis == "legacy":
        main()
    else:
        if not args.input.exists():
            parser.error("Prepared data not found. Run python -m src.download and python -m src.prepare first.")
        tracks = pd.read_parquet(args.input)
        if args.analysis in ("pca", "all"):
            for encoded, folder in [(False, "pca_audio"), (True, "pca_encoded")]:
                result = pca_dimension(tracks, include_categorical=encoded)
                save_analysis(result, args.output_dir / folder)
                print(folder, result["dimensions"].to_string(index=False), sep="\n")
            result = pca_logistic_comparison(tracks, n_splits=args.n_splits)
            save_analysis(result, args.output_dir / "pca_logistic")
        if args.analysis in ("single-feature", "all"):
            result = single_feature_classifiers(tracks, n_splits=args.n_splits)
            save_analysis(result, args.output_dir / "single_feature")
            print(result["summary"].to_string(index=False))
        if args.analysis in ("models", "all"):
            result = model_comparison(tracks, n_splits=args.n_splits, tune=args.tune,
                                      inner_splits=args.inner_splits)
            save_analysis(result, args.output_dir / ("models_tuned" if args.tune else "models_default"))
            print(result["summary"].to_string(index=False))
