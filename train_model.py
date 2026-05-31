"""
=============================================================================
  FASE 1: Training Script — Spatial-Based Health Risk Prediction System
  DKI Jakarta  |  K-Means Clustering + XGBoost Classifier
=============================================================================
  Output:
    - model_xgboost_health.pkl   (XGBoost model)
    - scaler_health.pkl          (StandardScaler)
    - kmeans_model.pkl           (K-Means model)
    - cluster_mapping.pkl        (cluster → label risiko)
=============================================================================
"""

import pandas as pd
import numpy as np
import joblib
import warnings
import os

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
import xgboost as xgb

warnings.filterwarnings("ignore")

# ── paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data.csv")

# ═══════════════════════════════════════════════════════════════════════════════
#  1. LOAD & PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("  FASE 1: LOAD & PREPROCESSING DATA")
print("=" * 70)

df = pd.read_csv(DATA_PATH)
print(f"\n✅ Data loaded: {df.shape[0]} baris, {df.shape[1]} kolom")
print(f"   Kolom: {list(df.columns)}")

# --- Bersihkan format angka (koma sebagai pemisah ribuan di data 2022) -------
numeric_cols = [
    "jumlah_penduduk_wni_wna",
    "jumlah_kepadatan",
    "kualitas_udara_pm_2.5",
    "kemungkinan_hujan",
    "persen_air_layak",
]

for col in numeric_cols:
    # Hapus koma yang digunakan sebagai pemisah ribuan, lalu konversi ke float
    df[col] = (
        df[col]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.replace('"', "", regex=False)
        .astype(float)
    )

print("\n✅ Kolom numerik berhasil dibersihkan & dikonversi ke float")
print(df[numeric_cols].describe().round(2))

# ═══════════════════════════════════════════════════════════════════════════════
#  2. K-MEANS CLUSTERING  (Labeling Tingkat Risiko)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("  FASE 2: K-MEANS CLUSTERING")
print("=" * 70)

# Fitur untuk clustering
cluster_features = [
    "jumlah_kepadatan",
    "kualitas_udara_pm_2.5",
    "kemungkinan_hujan",
    "persen_air_layak",
]

# StandardScaler — sangat penting karena satuan sangat berbeda
scaler = StandardScaler()
X_cluster_scaled = scaler.fit_transform(df[cluster_features])

print(f"\n✅ StandardScaler diterapkan pada {len(cluster_features)} fitur")

# Train K-Means (3 cluster risiko)
N_CLUSTERS = 3
kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
df["cluster_risiko"] = kmeans.fit_predict(X_cluster_scaled)

print(f"✅ K-Means selesai: {N_CLUSTERS} cluster")

# --- Mapping cluster ke label risiko ----------------------------------------
# Kita urutkan cluster berdasarkan rata-rata kepadatan penduduk
# Cluster dengan kepadatan tertinggi = risiko tertinggi
cluster_means = df.groupby("cluster_risiko")["jumlah_kepadatan"].mean()
sorted_clusters = cluster_means.sort_values().index.tolist()

risk_labels = {
    sorted_clusters[0]: "Rendah",
    sorted_clusters[1]: "Sedang",
    sorted_clusters[2]: "Tinggi",
}

df["label_risiko"] = df["cluster_risiko"].map(risk_labels)

print("\n📊 Distribusi Cluster Risiko:")
print("-" * 40)
for cluster_id in sorted_clusters:
    label = risk_labels[cluster_id]
    count = (df["cluster_risiko"] == cluster_id).sum()
    mean_kepadatan = cluster_means[cluster_id]
    print(
        f"   Cluster {cluster_id} ({label:>7}): {count:>4} wilayah  "
        f"| Rata-rata Kepadatan: {mean_kepadatan:,.0f} jiwa/km²"
    )

print(f"\n📊 Distribusi per Label:")
print(df["label_risiko"].value_counts().to_string())

# ═══════════════════════════════════════════════════════════════════════════════
#  3. XGBOOST CLASSIFIER
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("  FASE 3: XGBOOST CLASSIFIER")
print("=" * 70)

# Fitur X (5 fitur sesuai spesifikasi)
feature_cols = [
    "jumlah_penduduk_wni_wna",
    "jumlah_kepadatan",
    "kualitas_udara_pm_2.5",
    "kemungkinan_hujan",
    "persen_air_layak",
]

X = df[feature_cols].values
y = df["cluster_risiko"].values

# Scale menggunakan scaler yang SAMA (refit pada fitur lengkap untuk XGBoost)
scaler_xgb = StandardScaler()
X_scaled = scaler_xgb.fit_transform(X)

# Train / Test split (80:20)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n✅ Train/Test split: {len(X_train)} train / {len(X_test)} test")

# Inisialisasi & Train XGBoost Classifier
model_xgb = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    objective="multi:softmax",
    num_class=N_CLUSTERS,
    random_state=42,
    eval_metric="mlogloss",
    use_label_encoder=False,
)

model_xgb.fit(X_train, y_train)
print("✅ XGBoost model berhasil dilatih")

# --- Evaluasi ---------------------------------------------------------------
y_pred = model_xgb.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n🎯 AKURASI: {accuracy * 100:.2f}%")
print("\n📋 Classification Report:")
print("-" * 60)

# Buat target names sesuai urutan kelas
target_names = [risk_labels.get(i, f"Cluster {i}") for i in range(N_CLUSTERS)]
print(classification_report(y_test, y_pred, target_names=target_names))

print("📋 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# --- Feature Importance -----------------------------------------------------
print("\n📊 Feature Importance:")
print("-" * 40)
importances = model_xgb.feature_importances_
for feat, imp in sorted(zip(feature_cols, importances), key=lambda x: -x[1]):
    bar = "█" * int(imp * 50)
    print(f"   {feat:<30s} {imp:.4f}  {bar}")

# ═══════════════════════════════════════════════════════════════════════════════
#  4. SIMPAN MODEL & SCALER
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("  FASE 4: SIMPAN MODEL")
print("=" * 70)

# Simpan semua artefak
joblib.dump(model_xgb, os.path.join(BASE_DIR, "model_xgboost_health.pkl"))
joblib.dump(scaler_xgb, os.path.join(BASE_DIR, "scaler_health.pkl"))
joblib.dump(kmeans, os.path.join(BASE_DIR, "kmeans_model.pkl"))
joblib.dump(risk_labels, os.path.join(BASE_DIR, "cluster_mapping.pkl"))

# Simpan juga data yang sudah dilabeli
df.to_csv(os.path.join(BASE_DIR, "data_labeled.csv"), index=False)

print("\n✅ File berhasil disimpan:")
print("   📦 model_xgboost_health.pkl  — Model XGBoost")
print("   📦 scaler_health.pkl         — StandardScaler (5 fitur)")
print("   📦 kmeans_model.pkl          — Model K-Means")
print("   📦 cluster_mapping.pkl       — Mapping cluster → label")
print("   📦 data_labeled.csv          — Dataset + label risiko")

print("\n" + "=" * 70)
print("  ✅ TRAINING SELESAI — Semua model siap digunakan di Streamlit!")
print("=" * 70)
