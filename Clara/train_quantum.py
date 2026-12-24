"""Stage 6B: Train 4-qubit PennyLane Variational Quantum Classifier (VQC) on CEAS_08.csv."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from features import NUMERIC_FEATURE_NAMES, extract_numeric_features, feature_dict_to_vector

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "Data" / "CEAS_08.csv"
MODELS_DIR = PROJECT_ROOT / "models"
QUANTUM_MODEL_PATH = MODELS_DIR / "quantum.pkl"
METRICS_JSON_PATH = MODELS_DIR / "metrics.json"

SAMPLE_SIZE = 250
N_QUBITS = 4
N_LAYERS = 2
EPOCHS = 32
BATCH_SIZE = 25
LEARNING_RATE = 0.08
RANDOM_STATE = 42


def make_qnode(n_qubits: int = N_QUBITS):
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def circuit(x, weights):
        qml.AngleEmbedding(features=x, wires=range(n_qubits), rotation="Y")
        qml.StronglyEntanglingLayers(weights=weights, wires=range(n_qubits))
        return qml.expval(qml.PauliZ(0))

    return circuit


def expval_to_prob(expval):
    """Map PauliZ expectation in [-1, 1] to phishing probability in [0, 1]."""
    return 0.5 * (1.0 - expval)


def load_balanced_ceas(csv_path: Path, total_rows: int = SAMPLE_SIZE, seed: int = RANDOM_STATE) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    for col in ("sender", "subject", "body"):
        df[col] = df[col].fillna("").astype(str)
    df["urls"] = df["urls"].fillna(0).astype(int) if "urls" in df.columns else 0
    df["label"] = df["label"].astype(int)

    per_class = total_rows // 2
    # Use a distinct seed offset from classical sample while remaining fully deterministic
    df_0 = df[df["label"] == 0].sample(n=per_class, random_state=seed + 7)
    df_1 = df[df["label"] == 1].sample(n=per_class, random_state=seed + 7)
    balanced = pd.concat([df_0, df_1], axis=0).sample(frac=1.0, random_state=seed + 7).reset_index(drop=True)
    print(f"[Quantum] Balanced sample ready: {len(balanced)} rows ({per_class} per class)")
    return balanced


def build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    rows = [
        feature_dict_to_vector(extract_numeric_features(snd, subj, body, urls_hint=urls_flag))
        for snd, subj, body, urls_flag in zip(
            df["sender"].tolist(),
            df["subject"].tolist(),
            df["body"].tolist(),
            df["urls"].tolist(),
        )
    ]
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

    X_raw = build_feature_matrix(df)
    y = df["label"].to_numpy(dtype=np.float64)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.20, stratify=y.astype(int), random_state=RANDOM_STATE
    )

    # Standardization -> PCA(4) -> MinMaxScaler(0, pi) strictly fitted on train split
    std_scaler = StandardScaler()
    X_train_std = std_scaler.fit_transform(X_train_raw)
    X_test_std = std_scaler.transform(X_test_raw)

    pca = PCA(n_components=N_QUBITS, random_state=RANDOM_STATE)
    X_train_pca = pca.fit_transform(X_train_std)
    X_test_pca = pca.transform(X_test_std)

    angle_scaler = MinMaxScaler(feature_range=(0.0, np.pi))
    X_train_q = angle_scaler.fit_transform(X_train_pca)
    X_test_q = np.clip(angle_scaler.transform(X_test_pca), 0.0, np.pi)

    circuit = make_qnode(N_QUBITS)

    rng = np.random.default_rng(RANDOM_STATE)
    init_weights = rng.uniform(low=-0.25, high=0.25, size=(N_LAYERS, N_QUBITS, 3))
    weights = pnp.array(init_weights, requires_grad=True)
    bias = pnp.array(0.0, requires_grad=True)

    opt = qml.AdamOptimizer(stepsize=LEARNING_RATE)
    loss_history: list[float] = []

    def batch_predict_prob(w, b, X_batch):
        probs = []
        for x in X_batch:
            raw_p = expval_to_prob(circuit(x, w))
            # Soft calibration via learned scalar shift + clamp for BCE stability
            shifted = 1.0 / (1.0 + pnp.exp(-(4.0 * (raw_p - 0.5) + b)))
            probs.append(shifted)
        return pnp.stack(probs)

    def bce_loss(w, b, X_batch, y_batch):
        preds = batch_predict_prob(w, b, X_batch)
        eps = 1e-6
        preds = pnp.clip(preds, eps, 1.0 - eps)
        return -pnp.mean(y_batch * pnp.log(preds) + (1.0 - y_batch) * pnp.log(1.0 - preds))

    print(f"[Quantum] Training {N_QUBITS}-qubit VQC ({N_LAYERS} StronglyEntanglingLayers) for {EPOCHS} epochs...")
    t0 = time.perf_counter()
    n_train = len(X_train_q)
    for epoch in range(1, EPOCHS + 1):
        perm = rng.permutation(n_train)
        epoch_losses = []
        for start in range(0, n_train, BATCH_SIZE):
            b_idx = perm[start : start + BATCH_SIZE]
            X_b = pnp.array(X_train_q[b_idx], requires_grad=False)
            y_b = pnp.array(y_train[b_idx], requires_grad=False)
            (weights, bias), loss_val = opt.step_and_cost(
                lambda w, b: bce_loss(w, b, X_b, y_b),
                weights,
                bias,
            )
            epoch_losses.append(float(loss_val))
        mean_loss = float(np.mean(epoch_losses))
        loss_history.append(round(mean_loss, 5))
        if epoch in (1, 8, 16, 24, EPOCHS):
            print(f"  Epoch {epoch:02d}/{EPOCHS} — BCE loss: {mean_loss:.4f}")
    train_time = time.perf_counter() - t0

    # Evaluate on holdout split
    w_np = np.array(weights, dtype=np.float64)
    b_np = float(bias)

    def predict_single_prob(x_angle: np.ndarray) -> float:
        ev = float(circuit(x_angle, w_np))
        raw_p = 0.5 * (1.0 - ev)
        return float(1.0 / (1.0 + np.exp(-(4.0 * (raw_p - 0.5) + b_np))))

    t_lat = time.perf_counter()
    probs_test = np.array([predict_single_prob(x) for x in X_test_q], dtype=np.float64)
    avg_latency_ms = ((time.perf_counter() - t_lat) / len(X_test_q)) * 1000.0
    y_pred = (probs_test >= 0.5).astype(int)
    y_test_int = y_test.astype(int)

    # Compact ASCII circuit diagram
    sample_x = np.zeros(N_QUBITS)
    circuit_ascii = str(qml.draw(circuit)(sample_x, w_np))

    # Background sample for KernelSHAP / perturbation attribution (small & fast)
    bg_indices = rng.choice(len(X_train_q), size=min(24, len(X_train_q)), replace=False)
    background_q = X_train_q[bg_indices].astype(np.float64)
    background_raw = X_train_raw[bg_indices].astype(np.float64)

    metrics = {
        "model_name": "Quantum VQC (4-Qubit PennyLane)",
        "dataset": "CEAS_08.csv",
        "sample_size": SAMPLE_SIZE,
        "train_size": int(len(X_train_q)),
        "test_size": int(len(X_test_q)),
        "n_qubits": N_QUBITS,
        "n_layers": N_LAYERS,
        "epochs": EPOCHS,
        "accuracy": round(float(accuracy_score(y_test_int, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test_int, y_pred)), 4),
        "precision": round(float(precision_score(y_test_int, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test_int, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test_int, probs_test)), 4),
        "train_time_sec": round(float(train_time), 3),
        "avg_inference_ms": round(float(avg_latency_ms), 3),
        "confusion_matrix": confusion_matrix(y_test_int, y_pred).tolist(),
        "pca_explained_variance": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "loss_history": loss_history,
    }

    bundle = {
        "weights": w_np,
        "bias": b_np,
        "std_scaler": std_scaler,
        "pca": pca,
        "angle_scaler": angle_scaler,
        "feature_names": NUMERIC_FEATURE_NAMES,
        "n_qubits": N_QUBITS,
        "n_layers": N_LAYERS,
        "circuit_ascii": circuit_ascii,
        "background_q": background_q,
        "background_raw": background_raw,
        "metrics": metrics,
    }
    joblib.dump(bundle, QUANTUM_MODEL_PATH)
    update_metrics_json("quantum", metrics)

    print("\n=== Quantum VQC Model Summary ===")
    print(f"  Accuracy        : {metrics['accuracy']:.4f}")
    print(f"  F1-score        : {metrics['f1_score']:.4f}")
    print(f"  Precision       : {metrics['precision']:.4f}")
    print(f"  Recall          : {metrics['recall']:.4f}")
    print(f"  ROC-AUC         : {metrics['roc_auc']:.4f}")
    print(f"  PCA exp. var    : {metrics['pca_explained_variance']} (sum={sum(metrics['pca_explained_variance']):.2%})")
    print(f"  Train time      : {metrics['train_time_sec']:.2f}s")
    print(f"  Avg latency     : {metrics['avg_inference_ms']:.3f} ms/email")
    print(f"  Saved artifact  : {QUANTUM_MODEL_PATH}")


if __name__ == "__main__":
    main()
