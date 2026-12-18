# 02 · Customer Segmentation (K-Means)

## Problem
Group retail mall customers into distinct behavioral segments based on `Age`, `Annual Income (k$)`, and `Spending Score (1-100)`.

## Dataset / Inputs
- **Original:** Mall Customers dataset (`Mall_Customers.csv`).
- **Fallback:** Synthetic 5-cluster customer generator in `src/model.py` (200 samples).

## Architecture
```mermaid
flowchart LR
    A["Inputs: Age, Income, Spending Score"] --> B["StandardScaler"]
    B --> C["KMeans (k=5, k-means++)"]
    C --> D["Cluster ID (0..4)"]
```

## Tech Stack
`scikit-learn`, `pandas`, `numpy`, `joblib`, `streamlit`

## Metrics / Evaluation
- **Silhouette Score:** `0.4745`
- **Inertia (WCSS):** `112.54`

## Limitations
- Assumes spherical clusters of similar density; `k=5` is fixed based on Elbow/Silhouette analysis.

## Local Run
```bash
python src/model.py
streamlit run app.py
```
