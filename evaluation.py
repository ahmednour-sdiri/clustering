import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from clustering import DATA_PATH, OUT_DIR, load_and_engineer, transform_features


def main():
    df = load_and_engineer(DATA_PATH)
    X_scaled, _ = transform_features(df)

    rows = []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        rows.append({
            "K": k,
            "Inertia": round(km.inertia_, 1),
            "Silhouette": round(silhouette_score(X_scaled, labels), 4),
            "DB": round(davies_bouldin_score(X_scaled, labels), 4),
            "CH": round(calinski_harabasz_score(X_scaled, labels), 1),
        })

    eval_df = pd.DataFrame(rows)
    print("=== Évaluation K=2..10 ===")
    print(eval_df.to_string(index=False))

    base_k2 = KMeans(n_clusters=2, random_state=42, n_init=10).fit_predict(X_scaled)
    ari_scores = [
        adjusted_rand_score(
            base_k2,
            KMeans(n_clusters=2, random_state=s, n_init=10).fit_predict(X_scaled),
        )
        for s in [0, 7, 21, 99, 123]
    ]
    print(f"\n=== Stabilité K=2 (ARI moyen): {np.mean(ari_scores):.4f} ===")

    eval_df.to_csv(rf"{OUT_DIR}\evaluation_summary_k2_10.csv", index=False)


if __name__ == "__main__":
    main()