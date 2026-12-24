"""Stage 6A: Train classical hybrid email detector (XGBoost numeric + TF-IDF LogisticRegression text)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from features import NUMERIC_FEATURE_NAMES, clean_text_for_tfidf, extract_numeric_features, feature_dict_to_vector

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "Data" / "CEAS_08.csv"
MODELS_DIR = PROJECT_ROOT / "models"
CLASSICAL_MODEL_PATH = MODELS_DIR / "classical.pkl"
METRICS_JSON_PATH = MODELS_DIR / "metrics.json"

SAMPLE_SIZE = 20000
RANDOM_STATE = 42


def load_balanced_ceas(csv_path: Path, total_rows: int = SAMPLE_SIZE, seed: int = RANDOM_STATE) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    print(f"[Classical] Loaded {csv_path.name}: shape={df.shape}, columns={list(df.columns)}")
    print(f"[Classical] Label distribution:\n{df['label'].value_counts().to_dict()}")

    for col in ("sender", "subject", "body"):
        df[col] = df[col].fillna("").astype(str)
    if "urls" in df.columns:
        df["urls"] = df["urls"].fillna(0).astype(int)
    else:
        df["urls"] = 0
    df["label"] = df["label"].astype(int)

    per_class = total_rows // 2
    df_0 = df[df["label"] == 0].sample(n=per_class, random_state=seed)
    df_1 = df[df["label"] == 1].sample(n=per_class, random_state=seed)
    balanced = pd.concat([df_0, df_1], axis=0).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    print(f"[Classical] Balanced sample ready: {len(balanced)} rows ({per_class} per class)")
    return balanced


def build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    rows = []
    for snd, subj, body, urls_flag in zip(
        df["sender"].tolist(),
        df["subject"].tolist(),
        df["body"].tolist(),
        df["urls"].tolist(),
    ):
        feat = extract_numeric_features(snd, subj, body, urls_hint=urls_flag)
        rows.append(feature_dict_to_vector(feat))
    return np.vstack(rows)


def update_metrics_json(key: str, metrics: dict) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {}
    if METRICS_JSON_PATH.exists():
        try:
            payload = json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = {}
    payload[key] = metrics
    METRICS_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_balanced_ceas(DATA_PATH, SAMPLE_SIZE, RANDOM_STATE)

    t_feat = time.perf_counter()
    X_num = build_feature_matrix(df)
    X_text = [clean_text_for_tfidf(s, b) for s, b in zip(df["subject"].tolist(), df["body"].tolist())]
    y = df["label"].to_numpy(dtype=np.int32)
    print(f"[Classical] Extracted {X_num.shape[1]} numeric features + cleaned text in {time.perf_counter() - t_feat:.2f}s")

    idx = np.arange(len(y))
    idx_train, idx_test, y_train, y_test = train_test_split(
        idx, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    X_num_train, X_num_test = X_num[idx_train], X_num[idx_test]
    X_text_train = [X_text[i] for i in idx_train]
    X_text_test = [X_text[i] for i in idx_test]

    # Train XGBoost on numeric features
    t0 = time.perf_counter()
    xgb_model = XGBClassifier(
        n_estimators=220,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb_model.fit(X_num_train, y_train)
    xgb_train_time = time.perf_counter() - t0

    # Train TF-IDF + LogisticRegression on text
    t1 = time.perf_counter()
    tfidf_lr = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=15000,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=2,
                    strip_accents="unicode",
                ),
            ),
            (
                "clf",
                LogisticRegression(max_iter=1000, C=2.0, random_state=RANDOM_STATE),
            ),
        ]
    )
    tfidf_lr.fit(X_text_train, y_train)
    text_train_time = time.perf_counter() - t1

    total_train_time = xgb_train_time + text_train_time

    # Evaluate individual models and ensemble blend
    w_xgb, w_text = 0.30, 0.70
    p_xgb = xgb_model.predict_proba(X_num_test)[:, 1]
    p_text = tfidf_lr.predict_proba(X_text_test)[:, 1]
    p_ens = w_xgb * p_xgb + w_text * p_text
    y_pred_ens = (p_ens >= 0.5).astype(int)
    y_pred_xgb = (p_xgb >= 0.5).astype(int)
    y_pred_text = (p_text >= 0.5).astype(int)

    # Measure average single-email inference latency (ms) over 200 samples
    bench_n = min(200, len(idx_test))
    t_lat = time.perf_counter()
    for i in range(bench_n):
        _ = xgb_model.predict_proba(X_num_test[i : i + 1])[0, 1]
        _ = tfidf_lr.predict_proba([X_text_test[i]])[0, 1]
    avg_latency_ms = ((time.perf_counter() - t_lat) / bench_n) * 1000.0

    # Background numeric statistics for XAI reference
    background_stats = {
        "mean": np.mean(X_num_train, axis=0).tolist(),
        "std": np.std(X_num_train, axis=0).tolist(),
        "median": np.median(X_num_train, axis=0).tolist(),
    }

    metrics = {
        "model_name": "Classical Hybrid (XGBoost + TF-IDF LR)",
        "dataset": "CEAS_08.csv",
        "sample_size": SAMPLE_SIZE,
        "train_size": int(len(idx_train)),
        "test_size": int(len(idx_test)),
        "accuracy": round(float(accuracy_score(y_test, y_pred_ens)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred_ens)), 4),
        "precision": round(float(precision_score(y_test, y_pred_ens)), 4),
        "recall": round(float(recall_score(y_test, y_pred_ens)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, p_ens)), 4),
        "train_time_sec": round(float(total_train_time), 3),
        "avg_inference_ms": round(float(avg_latency_ms), 3),
        "confusion_matrix": confusion_matrix(y_test, y_pred_ens).tolist(),
        "ensemble_weights": {"xgboost": w_xgb, "tfidf_lr": w_text},
        "submodels": {
            "xgboost_numeric": {
                "accuracy": round(float(accuracy_score(y_test, y_pred_xgb)), 4),
                "f1_score": round(float(f1_score(y_test, y_pred_xgb)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, p_xgb)), 4),
                "train_time_sec": round(float(xgb_train_time), 3),
            },
            "tfidf_logreg": {
                "accuracy": round(float(accuracy_score(y_test, y_pred_text)), 4),
                "f1_score": round(float(f1_score(y_test, y_pred_text)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, p_text)), 4),
                "train_time_sec": round(float(text_train_time), 3),
            },
        },
    }

    bundle = {
        "xgb_model": xgb_model,
        "tfidf_lr": tfidf_lr,
        "feature_names": NUMERIC_FEATURE_NAMES,
        "ensemble_weights": {"xgboost": w_xgb, "tfidf_lr": w_text},
        "background_stats": background_stats,
        "metrics": metrics,
    }
    joblib.dump(bundle, CLASSICAL_MODEL_PATH)
    update_metrics_json("classical", metrics)

    print("\n=== Classical Hybrid Model Summary ===")
    print(f"  Accuracy        : {metrics['accuracy']:.4f}")
    print(f"  F1-score        : {metrics['f1_score']:.4f}")
    print(f"  Precision       : {metrics['precision']:.4f}")
    print(f"  Recall          : {metrics['recall']:.4f}")
    print(f"  ROC-AUC         : {metrics['roc_auc']:.4f}")
    print(f"  XGB F1 / Acc    : {metrics['submodels']['xgboost_numeric']['f1_score']:.4f} / {metrics['submodels']['xgboost_numeric']['accuracy']:.4f}")
    print(f"  TF-IDF F1 / Acc : {metrics['submodels']['tfidf_logreg']['f1_score']:.4f} / {metrics['submodels']['tfidf_logreg']['accuracy']:.4f}")
    print(f"  Train time      : {metrics['train_time_sec']:.2f}s")
    print(f"  Avg latency     : {metrics['avg_inference_ms']:.3f} ms/email")
    print(f"  Saved artifact  : {CLASSICAL_MODEL_PATH}")


if __name__ == "__main__":
    main()
