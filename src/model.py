from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]


def generate_synthetic_customers(n_samples: int = 200, random_state: int = 42) -> pd.DataFrame:
    """Generate synthetic Mall Customers dataset with 5 natural segments."""
    rng = np.random.default_rng(random_state)
    centers = [
        (25, 25, 78),   # Young high spenders
        (45, 25, 20),   # Low income, low spend
        (33, 86, 82),   # High income, high spend (VIP)
        (41, 88, 17),   # High income, low spend (Careful)
        (43, 55, 50),   # Average middle
    ]
    rows = []
    per_cluster = n_samples // len(centers)
    for age_c, inc_c, spd_c in centers:
        ages = rng.normal(age_c, 6, per_cluster).clip(18, 70).round(0)
        incomes = rng.normal(inc_c, 9, per_cluster).clip(15, 140).round(0)
        spends = rng.normal(spd_c, 9, per_cluster).clip(1, 99).round(0)
        for a, i, s in zip(ages, incomes, spends):
            rows.append((a, i, s))
    return pd.DataFrame(rows, columns=FEATURES)


def train_and_save(
    n_clusters: int = 5,
    data_path: Path | None = None,
    artifact_path: Path = Path(__file__).resolve().parent.parent / "artifacts" / "kmeans_model.joblib",
) -> Tuple[KMeans, StandardScaler, Dict[str, float]]:
    if data_path and data_path.exists():
        df = pd.read_csv(data_path)
    else:
        df = generate_synthetic_customers()

    X = df[FEATURES]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=42)
    labels = kmeans.fit_predict(X_scaled)

    metrics = {
        "silhouette": float(silhouette_score(X_scaled, labels)),
        "inertia": float(kmeans.inertia_),
        "n_clusters": int(n_clusters),
    }

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"kmeans": kmeans, "scaler": scaler, "metrics": metrics, "features": FEATURES}, artifact_path)
    return kmeans, scaler, metrics


def load_artifact(
    artifact_path: Path = Path(__file__).resolve().parent.parent / "artifacts" / "kmeans_model.joblib",
) -> dict | None:
    if artifact_path.exists():
        return joblib.load(artifact_path)
    return None


def predict_segment(age: float, income: float, spending_score: float, artifact: dict | None = None) -> int:
    if artifact is None:
        artifact = load_artifact()
    if artifact is None:
        kmeans, scaler, _ = train_and_save()
    else:
        kmeans, scaler = artifact["kmeans"], artifact["scaler"]
    X = pd.DataFrame([[age, income, spending_score]], columns=FEATURES)
    return int(kmeans.predict(scaler.transform(X))[0])


if __name__ == "__main__":
    _, _, m = train_and_save()
    print(f"K-Means Segmentation -> Silhouette: {m['silhouette']:.4f}, Inertia: {m['inertia']:.2f}")
