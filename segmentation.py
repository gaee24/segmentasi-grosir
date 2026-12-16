"""Logika inti segmentasi pelanggan grosir (dipakai oleh app.py dan api.py)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import FunctionTransformer, PowerTransformer, RobustScaler, StandardScaler

DATA_PATH = Path(__file__).parent / "Wholesale_customers_data.csv"
SPEND = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]
CHANNEL = {1: "Horeca", 2: "Retail"}
REGION = {1: "Lisbon", 2: "Oporto", 3: "Lainnya"}
SEED = 42
K_FINAL = 3
ALGOS = ["K-Means", "Hierarchical (Ward)", "GMM"]

RECOMMENDATION = {
    "Ritel Grocery & Kebersihan": "Dominan di Milk, Grocery, dan Detergents_Paper. Tawarkan paket bundling "
    "kebutuhan toko (susu, bahan pokok, kebersihan) dan diskon volume untuk pembelian rutin.",
    "Horeca Fresh & Frozen Besar": "Belanja besar di Fresh, Frozen, dan Delicassen. Prioritaskan pengiriman "
    "cepat produk segar, kontrak pasokan, dan program pelanggan prioritas.",
    "Horeca Volume Kecil": "Belanja rendah di hampir semua kategori. Dorong peningkatan nilai transaksi "
    "lewat promo pembelian minimum dan rekomendasi produk pelengkap.",
}


def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def iqr_outliers(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n = int(((df[c] < lo) | (df[c] > hi)).sum())
        rows.append({
            "Fitur": c, "Q1": q1, "Q3": q3, "IQR": iqr,
            "Batas bawah": lo, "Batas atas": hi,
            "Jumlah outlier": n, "% outlier": 100 * n / len(df),
        })
    return pd.DataFrame(rows)


def scaler_comparison(X: pd.DataFrame, col: str = "Fresh") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Bandingkan statistik deskriptif Asli, StandardScaler, dan RobustScaler untuk satu fitur."""
    X_num = X[SPEND].astype(float)
    std_df = pd.DataFrame(StandardScaler().fit_transform(X_num), columns=SPEND, index=X.index)
    rob_df = pd.DataFrame(RobustScaler().fit_transform(X_num), columns=SPEND, index=X.index)
    summary = pd.DataFrame({
        "Asli (Raw)": X_num[col],
        "StandardScaler": std_df[col],
        "RobustScaler": rob_df[col],
    }).describe()
    return summary, std_df, rob_df


def transform_variants(X: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Empat varian data: asli (distandarisasi), Log, Box-Cox, Yeo-Johnson."""
    X = X.astype(float)
    out = {
        "Asli (standarisasi)": StandardScaler().fit_transform(X),
        "Log": StandardScaler().fit_transform(FunctionTransformer(np.log1p).fit_transform(X)),
        "Box-Cox": PowerTransformer("box-cox").fit_transform(X),
        "Yeo-Johnson": PowerTransformer("yeo-johnson").fit_transform(X),
    }
    return {k: pd.DataFrame(v, columns=X.columns, index=X.index) for k, v in out.items()}


def fit_labels(algo: str, Z: np.ndarray, k: int) -> np.ndarray:
    if algo == "K-Means":
        return KMeans(k, init="k-means++", n_init=10, random_state=SEED).fit_predict(Z)
    if algo == "Hierarchical (Ward)":
        return AgglomerativeClustering(k, linkage="ward").fit_predict(Z)
    gm = GaussianMixture(k, random_state=SEED).fit(Z)
    return gm.predict(Z)


def evaluate(Z: np.ndarray, ks=range(2, 9)) -> pd.DataFrame:
    rows = []
    for algo in ALGOS:
        for k in ks:
            lab = fit_labels(algo, Z, k)
            rows.append({
                "Algoritma": algo,
                "k": k,
                "Silhouette": silhouette_score(Z, lab),
                "Davies-Bouldin": davies_bouldin_score(Z, lab),
            })
    return pd.DataFrame(rows)


def name_clusters(profile: pd.DataFrame) -> dict[int, str]:
    """Beri nama segmen (skema 3 klaster untuk Wholesale Customers)."""
    rel = profile / profile.mean()
    retail = int(rel["Detergents_Paper"].idxmax())
    rest = [c for c in profile.index if c != retail]
    fresh = int(rel.loc[rest, "Fresh"].idxmax())
    small = [c for c in rest if c != fresh][0]
    return {
        retail: "Ritel Grocery & Kebersihan",
        fresh: "Horeca Fresh & Frozen Besar",
        small: "Horeca Volume Kecil",
    }


def cluster_share_pct(df_labeled: pd.DataFrame, group_col: str = "Segmen") -> pd.DataFrame:
    """Hitung proporsi persentase pengeluaran tiap kategori terhadap total belanja per klaster."""
    prof = df_labeled.groupby(group_col)[SPEND].mean()
    total = prof.sum(axis=1)
    return prof.div(total, axis=0) * 100


@dataclass
class SegModel:
    transformer: PowerTransformer
    kmeans: KMeans
    names: dict
    profile: pd.DataFrame
    labels: np.ndarray
    Z: np.ndarray


def train_final(df: pd.DataFrame) -> SegModel:
    pt = PowerTransformer("box-cox")
    Z = pt.fit_transform(df[SPEND].astype(float))
    km = KMeans(K_FINAL, init="k-means++", n_init=10, random_state=SEED).fit(Z)
    profile = df[SPEND].groupby(km.labels_).mean()
    return SegModel(pt, km, name_clusters(profile), profile, km.labels_, Z)


def predict(model: SegModel, X: pd.DataFrame) -> pd.DataFrame:
    X = X[SPEND].astype(float)
    if X.isna().any().any():
        raise ValueError("Terdapat nilai kosong (NaN) pada kolom belanja.")
    if (X <= 0).any().any():
        raise ValueError("Semua nilai belanja harus > 0 (syarat transformasi Box-Cox).")
    Z = model.transformer.transform(X)
    cid = model.kmeans.predict(Z)
    dist = model.kmeans.transform(Z)
    out = X.copy()
    out["Klaster"] = cid
    out["Segmen"] = [model.names[c] for c in cid]
    for c in range(K_FINAL):
        out[f"Jarak ke {model.names[c]}"] = dist[:, c]
    return out