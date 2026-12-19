import json
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

DATA_PATH = r"C:\Users\ahmed nour\Downloads\clustering\marketing_campaign.csv"
OUT_DIR = r"C:\Users\ahmed nour\Downloads\clustering"

K_CLUSTERS = 4

# Paramètres Income (filtre, bornes, pondération)
MIN_INCOME = 10000.0
MAX_INCOME = 160000.0  # None pour désactiver le plafond métier
INCOME_WEIGHT = 1.0    # < 1.0 réduit l'impact, > 1.0 l'augmente

SELECTED_FEATURES = [
    "Income",
    "Total_Spent",
    "Total_Purchases",
    "Web_Ratio",
    "Catalog_Ratio",
    "NumWebVisitsMonth",
    "Family_Size",
    "Wine_Share",
    "Meat_Share",
    "Deal_Ratio",
    "Tenure_Days",
    "Accepted_Cmp_Total",
]

LOG_FEATURES = [
    "Income",
    "Total_Spent",
    "Total_Purchases",
    "NumWebVisitsMonth",
    "Tenure_Days",
    "Accepted_Cmp_Total",
]

CLIP_HIGH_COLS = ["Income", "Total_Spent", "NumWebVisitsMonth", "Tenure_Days"]


def engineer_features(df: pd.DataFrame):
    df = df.copy()
    df["Dt_Customer"] = pd.to_datetime(
        df["Dt_Customer"], format="%d-%m-%Y", errors="coerce"
    )
    ref_date = (
        df["Dt_Customer"].max()
        if df["Dt_Customer"].notna().any()
        else pd.Timestamp("2026-12-31")
    )
    df["Tenure_Days"] = (ref_date - df["Dt_Customer"]).dt.days.clip(lower=0)
    df["Age"] = (ref_date.year - df["Year_Birth"]).clip(18, 95)

    mnt_cols = [
        "MntWines",
        "MntFruits",
        "MntMeatProducts",
        "MntFishProducts",
        "MntSweetProducts",
        "MntGoldProds",
    ]
    mnt = df[mnt_cols].fillna(0)
    df["Total_Spent"] = mnt.sum(axis=1)
    denom_spent = df["Total_Spent"] + 1.0
    df["Wine_Share"] = mnt["MntWines"] / denom_spent
    df["Meat_Share"] = mnt["MntMeatProducts"] / denom_spent

    children = df["Kidhome"].fillna(0) + df["Teenhome"].fillna(0)
    df["Family_Size"] = children + np.where(
        df["Marital_Status"].isin(["Married", "Together"]), 2, 1
    )

    web = df["NumWebPurchases"].fillna(0)
    cat = df["NumCatalogPurchases"].fillna(0)
    store = df["NumStorePurchases"].fillna(0)
    deals = df["NumDealsPurchases"].fillna(0)

    df["Total_Purchases"] = web + cat + store
    denom_purch = df["Total_Purchases"] + 1.0
    df["Web_Ratio"] = web / denom_purch
    df["Catalog_Ratio"] = cat / denom_purch
    df["Deal_Ratio"] = deals / denom_purch

    cmp_cols = [
        "AcceptedCmp1",
        "AcceptedCmp2",
        "AcceptedCmp3",
        "AcceptedCmp4",
        "AcceptedCmp5",
        "Response",
    ]
    present_cmp = [c for c in cmp_cols if c in df.columns]
    df["Accepted_Cmp_Total"] = (
        df[present_cmp].fillna(0).sum(axis=1) if present_cmp else 0
    )
    return df, ref_date


def load_clean_data(
    path: str,
    min_income: float = MIN_INCOME,
    max_income: float | None = MAX_INCOME,
    return_meta: bool = False,
):
    df = pd.read_csv(path, sep="\t")
    df = df.dropna(subset=["ID", "Income"]).copy()
    df = df[df["Income"] >= min_income].copy()
    if max_income is not None:
        df = df[df["Income"] <= max_income].copy()

    df, ref_date = engineer_features(df)
    df = df[df["Age"].between(18, 95)].copy()

    clip_thresholds = {}
    for col in CLIP_HIGH_COLS:
        if col in df.columns:
            q_hi = float(df[col].quantile(0.995))
            clip_thresholds[col] = q_hi
            df[col] = df[col].clip(upper=q_hi)

    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=SELECTED_FEATURES).copy()

    if return_meta:
        meta = {
            "ref_date": ref_date.strftime("%Y-%m-%d"),
            "min_income": min_income,
            "max_income": max_income,
            "income_weight": INCOME_WEIGHT,
            "clip_p995": clip_thresholds,
        }
        return df, meta
    return df


def normalize_features(
    df: pd.DataFrame,
    scaler: StandardScaler | None = None,
    income_weight: float = INCOME_WEIGHT,
):
    X = df[SELECTED_FEATURES].copy()
    for col in LOG_FEATURES:
        X[col] = np.log1p(np.clip(X[col], a_min=0.0, a_max=None))

    if scaler is None:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)

    X_df = pd.DataFrame(X_scaled, columns=SELECTED_FEATURES, index=df.index)
    X_df["Income"] = X_df["Income"] * income_weight
    return X_df.to_numpy(), scaler


def plot_visuals(
    df: pd.DataFrame, X_scaled: np.ndarray, km: KMeans, out_dir: str
) -> None:
    os.makedirs(out_dir, exist_ok=True)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    df["PCA1"] = coords[:, 0]
    df["PCA2"] = coords[:, 1]
    var_exp = pca.explained_variance_ratio_ * 100

    # 1. PCA 2D
    plt.figure(figsize=(9, 5.8))
    for c in sorted(df["Cluster"].unique()):
        mask = df["Cluster"] == c
        plt.scatter(
            coords[mask, 0],
            coords[mask, 1],
            label=f"Cluster {c} (n={mask.sum()})",
            alpha=0.65,
            s=20,
        )
    plt.xlabel(f"PCA 1 ({var_exp[0]:.1f}%)")
    plt.ylabel(f"PCA 2 ({var_exp[1]:.1f}%)")
    plt.title(f"PCA 2D - K={K_CLUSTERS} (Income w={INCOME_WEIGHT})")
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"pca_clusters_k{K_CLUSTERS}_inc.png"), dpi=150)
    plt.close()

    # 2. Importance discriminante
    centers = pd.DataFrame(km.cluster_centers_, columns=SELECTED_FEATURES)
    importance = centers.std(axis=0).sort_values(ascending=False)
    plt.figure(figsize=(9, 4.5))
    plt.barh(importance.index[::-1], importance.values[::-1])
    plt.xlabel("Centroid Std (scaled space)")
    plt.title(f"Feature Importance - K={K_CLUSTERS}")
    plt.tight_layout()
    plt.savefig(
        os.path.join(out_dir, f"feature_importance_k{K_CLUSTERS}_inc.png"), dpi=150
    )
    plt.close()

    # 3. Heatmap Z-score
    summary_mean = df.groupby("Cluster")[SELECTED_FEATURES].mean()
    z_profile = (summary_mean - summary_mean.mean()) / summary_mean.std(ddof=0).replace(
        0, 1
    )
    x_idx = np.arange(len(SELECTED_FEATURES))

    plt.figure(figsize=(11.5, 4.5))
    plt.imshow(z_profile.values, aspect="auto", cmap="coolwarm", vmin=-2, vmax=2)
    plt.colorbar(label="Z-score")
    plt.xticks(x_idx, SELECTED_FEATURES, rotation=28, ha="right")
    plt.yticks(range(len(z_profile.index)), [f"Cluster {i}" for i in z_profile.index])
    plt.title(f"Profiles Heatmap - K={K_CLUSTERS}")
    plt.tight_layout()
    plt.savefig(
        os.path.join(out_dir, f"heatmap_clusters_k{K_CLUSTERS}_inc.png"), dpi=150
    )
    plt.close()


def main():
    df, meta = load_clean_data(DATA_PATH, MIN_INCOME, MAX_INCOME, return_meta=True)
    X_scaled, scaler = normalize_features(df, income_weight=INCOME_WEIGHT)

    km = KMeans(n_clusters=K_CLUSTERS, random_state=42, n_init=20)
    df["Cluster"] = km.fit_predict(X_scaled)

    sil = silhouette_score(X_scaled, df["Cluster"])
    db = davies_bouldin_score(X_scaled, df["Cluster"])
    ch = calinski_harabasz_score(X_scaled, df["Cluster"])
    ari = float(
        np.mean([
            adjusted_rand_score(
                df["Cluster"].values,
                KMeans(n_clusters=K_CLUSTERS, random_state=s, n_init=20).fit_predict(
                    X_scaled
                ),
            )
            for s in [0, 7, 21, 99, 123]
        ])
    )

    print(f"K={K_CLUSTERS} inc -> Sil={sil:.4f} | DB={db:.4f} | CH={ch:.1f} | ARI={ari:.4f}")
    print(df["Cluster"].value_counts().sort_index())

    profiles = df.groupby("Cluster")[SELECTED_FEATURES].mean().round(2)
    print("\nMoyennes métier par cluster:")
    print(profiles.to_string())

    plot_visuals(df, X_scaled, km, OUT_DIR)

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(
        os.path.join(OUT_DIR, f"pipeline_meta_k{K_CLUSTERS}_inc.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(meta, f, indent=2)
    profiles.to_csv(os.path.join(OUT_DIR, f"profiles_k{K_CLUSTERS}_inc.csv"))
    df.to_csv(os.path.join(OUT_DIR, f"clusters_k{K_CLUSTERS}_inc.csv"), index=False)
    joblib.dump(scaler, os.path.join(OUT_DIR, f"scaler_k{K_CLUSTERS}_inc.joblib"))
    joblib.dump(km, os.path.join(OUT_DIR, f"kmeans_k{K_CLUSTERS}_inc.joblib"))


if __name__ == "__main__":
    main()