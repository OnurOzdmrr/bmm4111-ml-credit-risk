"""
BMM4111 — Makine Öğrenmesi Dönem Ödevi
Bir Veri Kümesi, Üç Problem: Sınıflandırma, Regresyon ve Kümeleme

Veri Kümesi: Credit Risk Dataset (OpenML ID: 43454 / Kaggle laotse/credit-risk-dataset)
Çalıştırma: python src/ml_pipeline.py
"""

import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error,
    silhouette_score,
)

# =============================================================================
# 0. GENEL AYARLAR VE YENİDEN ÜRETİLEBİLİRLİK (REPRODUCIBILITY)
# =============================================================================
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
FIG_DIR = ROOT_DIR / "figures"
RES_DIR = ROOT_DIR / "results"

for d in (DATA_DIR, FIG_DIR, RES_DIR):
    d.mkdir(parents=True, exist_ok=True)

DATA_PATH = DATA_DIR / "credit_risk_dataset.csv"

sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 10


def load_dataset() -> pd.DataFrame:
    """Yerel CSV mevcutsa yükler; yoksa OpenML (ID=43454) üzerinden indirir."""
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
        print(f"[VERİ] Yerel dosyadan yüklendi: {DATA_PATH} -> {df.shape}")
    else:
        print("[VERİ] OpenML (ID=43454) üzerinden indiriliyor...")
        ds = fetch_openml(data_id=43454, as_frame=True, parser="auto")
        df = ds.frame
        df.to_csv(DATA_PATH, index=False)
        print(f"[VERİ] İndirildi ve kaydedildi: {DATA_PATH} -> {df.shape}")
    return df


def make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """
    Sızıntısız ön işleme boru hattı:
    - Sayısal: Eğitim medyanı ile eksik doldurma + Standartlaştırma (z-skoru)
    - Kategorik: One-Hot Encoding (bilinmeyen kategoriler güvenli şekilde yok sayılır)
    """
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ],
        remainder="drop",
    )


def run_eda_and_cleaning(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Ham veriyi analiz eder, deterministik veri temizliği uygular ve EDA grafiği çizer."""
    print("\n" + "=" * 72)
    print("BÖLÜM 1: VERİ TANIMA VE VERİ KALİTESİ DENETİMİ (EDA)")
    print("=" * 72)

    raw_rows, raw_cols = df_raw.shape
    n_duplicates = int(df_raw.duplicated().sum())
    n_age_impossible = int((df_raw["person_age"] > 100).sum())
    n_emp_impossible = int((df_raw["person_emp_length"] > 60).sum())

    # 1. Tekrar eden satırların bölmeden ÖNCE çıkarılması (train-test sızıntısını önler)
    df = df_raw.drop_duplicates().copy()
    # 2. Sabit alan kurallarıyla fiziksel olarak imkânsız kayıtların çıkarılması
    # (İstatistik/çeyreklik öğrenmediği için veri sızıntısı oluşturmaz)
    impossible_mask = (df["person_age"] > 100) | (
        df["person_emp_length"].notna() & (df["person_emp_length"] > 60)
    )
    n_impossible_removed = int(impossible_mask.sum())
    df = df[~impossible_mask].reset_index(drop=True)

    feature_cols = [c for c in df.columns if c not in ("loan_status", "loan_int_rate")]
    num_cols = df[feature_cols].select_dtypes(include=np.number).columns.tolist()
    cat_cols = df[feature_cols].select_dtypes(exclude=np.number).columns.tolist()

    missing_clean = {k: int(v) for k, v in df.isnull().sum().items() if v > 0}
    class_dist = df["loan_status"].value_counts().sort_index().to_dict()
    class_pct = (df["loan_status"].value_counts(normalize=True).sort_index() * 100).round(2).to_dict()

    iqr_outliers = {}
    for col in num_cols + ["loan_int_rate"]:
        s = df[col].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        cnt = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        iqr_outliers[col] = {"count": cnt, "pct": round(cnt / len(s) * 100, 2)}

    eda_summary = {
        "dataset_name": "Credit Risk Dataset",
        "source": "OpenML ID 43454 (Kaggle: laotse/credit-risk-dataset)",
        "raw_shape": [raw_rows, raw_cols],
        "exact_duplicates_removed": n_duplicates,
        "impossible_age_gt_100": n_age_impossible,
        "impossible_emp_gt_60": n_emp_impossible,
        "impossible_rows_removed_after_dedup": n_impossible_removed,
        "clean_shape": [int(df.shape[0]), int(df.shape[1])],
        "n_features_X": len(feature_cols),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "missing_values_clean": missing_clean,
        "class_distribution": {str(k): int(v) for k, v in class_dist.items()},
        "class_percentages": {str(k): float(v) for k, v in class_pct.items()},
        "loan_int_rate_stats": {
            "count": int(df["loan_int_rate"].notna().sum()),
            "missing": int(df["loan_int_rate"].isna().sum()),
            "min": round(float(df["loan_int_rate"].min()), 2),
            "median": round(float(df["loan_int_rate"].median()), 2),
            "mean": round(float(df["loan_int_rate"].mean()), 2),
            "std": round(float(df["loan_int_rate"].std()), 2),
            "max": round(float(df["loan_int_rate"].max()), 2),
        },
        "iqr_outliers": iqr_outliers,
        "numeric_describe": df[num_cols + ["loan_int_rate"]].describe().round(3).to_dict(),
    }

    print(f"Ham veri: {raw_rows} satır, {raw_cols} sütun")
    print(f"Çıkarılan birebir tekrar: {n_duplicates} | İmkânsız kayıt: {n_impossible_removed}")
    print(f"Temiz veri: {df.shape[0]} satır, {len(feature_cols)} özellik ({len(num_cols)} sayısal, {len(cat_cols)} kategorik)")
    print(f"Kalan eksikler: {missing_clean}")
    print(f"Sınıf dağılımı (loan_status): {class_dist} ({class_pct}%)")

    # EDA Görseli (4 panelli özet)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # Panel 1: Sınıf dağılımı
    ax = axes[0, 0]
    counts = df["loan_status"].value_counts().sort_index()
    bars = ax.bar(
        ["0: Ödendi (Sağlam)", "1: Temerrüt (Riskli)"],
        counts.values,
        color=["#2b7bba", "#d95f02"],
        edgecolor="black",
        alpha=0.88,
    )
    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 400,
            f"{val:,}\n(%{val / len(df) * 100:.1f})",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_title("Sınıflandırma Hedefi Dağılımı (loan_status)")
    ax.set_ylabel("Gözlem Sayısı")
    ax.set_ylim(0, counts.max() * 1.18)

    # Panel 2: Regresyon hedefi dağılımı
    ax = axes[0, 1]
    rates = df["loan_int_rate"].dropna()
    sns.histplot(rates, bins=35, kde=True, color="#1b9e77", ax=ax)
    ax.axvline(rates.mean(), color="red", linestyle="--", label=f"Ortalama: {rates.mean():.2f}%")
    ax.axvline(rates.median(), color="navy", linestyle=":", label=f"Medyan: {rates.median():.2f}%")
    ax.set_title("Regresyon Hedefi Dağılımı (loan_int_rate, %)")
    ax.set_xlabel("Kredi Faiz Oranı (%)")
    ax.set_ylabel("Frekans")
    ax.legend()

    # Panel 3: Kredi derecesine göre faiz oranı (boxplot)
    ax = axes[1, 0]
    grade_order = sorted(df["loan_grade"].unique())
    sns.boxplot(
        data=df.dropna(subset=["loan_int_rate"]),
        x="loan_grade",
        y="loan_int_rate",
        order=grade_order,
        palette="viridis",
        ax=ax,
    )
    ax.set_title("Kredi Derecesine (loan_grade) Göre Faiz Oranı")
    ax.set_xlabel("Kredi Derecesi")
    ax.set_ylabel("Faiz Oranı (%)")

    # Panel 4: Sayısal özelliklerde ölçek farkı (log10 ekseni)
    ax = axes[1, 1]
    scale_df = df[num_cols].copy()
    scale_df["person_emp_length"] = scale_df["person_emp_length"].fillna(scale_df["person_emp_length"].median())
    mins = scale_df.min()
    meds = scale_df.median()
    maxs = scale_df.max()
    y_pos = np.arange(len(num_cols))
    ax.hlines(y_pos, np.maximum(mins, 1e-2), maxs, color="#555555", linewidth=2.5, alpha=0.8)
    ax.scatter(meds.clip(lower=1e-2), y_pos, color="#d95f02", s=65, zorder=3, label="Medyan")
    ax.scatter(maxs, y_pos, color="#2b7bba", s=55, zorder=3, label="Maksimum")
    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(num_cols)
    ax.set_title("Sayısal Özelliklerde Ölçek Farkı (Logaritmik Eksen)")
    ax.set_xlabel("Değer Aralığı (log10 ölçeği)")
    ax.legend(loc="lower right")

    plt.suptitle("Credit Risk Veri Kümesi — Keşifsel Veri Analizi (EDA) Özeti", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_eda_distributions_and_missing.png", bbox_inches="tight")
    plt.close()

    return df, eda_summary


def run_classification(df: pd.DataFrame, num_cols: list[str], cat_cols: list[str]) -> dict:
    """Bölüm 3.1: Sınıflandırma (y = loan_status) deneyleri."""
    print("\n" + "=" * 72)
    print("BÖLÜM 2: SINIFLANDIRMA (Hedef: loan_status)")
    print("=" * 72)

    X = df[num_cols + cat_cols].copy()
    y = df["loan_status"].astype(int).copy()

    # Önce stratified bölme (dengesiz sınıf dağılımı nedeniyle)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Eğitim: {X_train.shape} (Temerrüt oranı: %{y_train.mean()*100:.2f})")
    print(f"Test  : {X_test.shape} (Temerrüt oranı: %{y_test.mean()*100:.2f})")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["f1", "f1_macro", "accuracy", "precision", "recall", "roc_auc"]

    # -------------------------------------------------------------------------
    # A) ANN Mimari ve Hiperparametre Denemesi (Yalnız Eğitim Kümesinde 5-Katlı CV)
    # -------------------------------------------------------------------------
    ann_configs = [
        ("ANN-1: (16,), α=1e-4, ES=True", MLPClassifier(hidden_layer_sizes=(16,), alpha=1e-4, max_iter=300, early_stopping=True, random_state=RANDOM_STATE)),
        ("ANN-2: (64,), α=1e-4, ES=True", MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-4, max_iter=300, early_stopping=True, random_state=RANDOM_STATE)),
        ("ANN-3: (64, 32), α=1e-4, ES=True", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-4, max_iter=300, early_stopping=True, random_state=RANDOM_STATE)),
        ("ANN-4: (128, 64), α=1e-4, ES=False", MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-4, max_iter=200, early_stopping=False, random_state=RANDOM_STATE)),
        ("ANN-5: (128, 64), α=0.1, ES=True", MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-1, max_iter=300, early_stopping=True, random_state=RANDOM_STATE)),
    ]

    print("\n--- ANN Mimari ve Düzenlileştirme Denemesi (5-Katlı Stratified CV) ---")
    ann_results = []
    for label, mlp in ann_configs:
        pipe = Pipeline([("pre", make_preprocessor(num_cols, cat_cols)), ("clf", mlp)])
        cv_res = cross_validate(pipe, X_train, y_train, cv=skf, scoring=scoring, return_train_score=True, n_jobs=-1)
        row = {
            "config": label,
            "train_f1": round(float(cv_res["train_f1"].mean()), 4),
            "cv_f1": round(float(cv_res["test_f1"].mean()), 4),
            "cv_f1_std": round(float(cv_res["test_f1"].std()), 4),
            "gap_f1": round(float(cv_res["train_f1"].mean() - cv_res["test_f1"].mean()), 4),
            "cv_macro_f1": round(float(cv_res["test_f1_macro"].mean()), 4),
            "cv_acc": round(float(cv_res["test_accuracy"].mean()), 4),
        }
        ann_results.append(row)
        print(f"  {label:38s} | Tr_F1={row['train_f1']:.4f} | CV_F1={row['cv_f1']:.4f} ± {row['cv_f1_std']:.4f} | Fark={row['gap_f1']:+.4f}")

    # ANN Deneyi Grafiği
    fig, ax = plt.subplots(figsize=(10, 5.2))
    labels = [r["config"].replace("ANN-", "A") for r in ann_results]
    x = np.arange(len(labels))
    w = 0.35
    b1 = ax.bar(x - w / 2, [r["train_f1"] for r in ann_results], w, label="Eğitim F1 (CV Ort.)", color="#4c72b0")
    b2 = ax.bar(x + w / 2, [r["cv_f1"] for r in ann_results], w, yerr=[r["cv_f1_std"] for r in ann_results], capsize=4, label="Doğrulama (CV) F1", color="#dd8452")
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008, f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8.5)
    for bar, r in zip(b2, ann_results):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + r["cv_f1_std"] + 0.005, f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0.70, 0.96)
    ax.set_ylabel("Pozitif Sınıf (Temerrüt=1) F1 Skoru")
    ax.set_title("Yapay Sinir Ağı (ANN) Mimari ve Düzenlileştirme Denemesi (5-Katlı CV)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_clf_ann_hyperparameter_study.png", bbox_inches="tight")
    plt.close()

    # -------------------------------------------------------------------------
    # B) Ana Model Karşılaştırması (CV ile Seçim + Kilitli Test Değerlendirmesi)
    # -------------------------------------------------------------------------
    models = {
        "Baseline (En Sık Sınıf)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest (Kısıtsız)": RandomForestClassifier(n_estimators=200, max_depth=None, random_state=RANDOM_STATE, n_jobs=-1),
        "Random Forest (Düzenlileştirilmiş)": RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=-1),
        "ANN (MLP: 128-64, α=0.1, ES)": MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-1, max_iter=300, early_stopping=True, random_state=RANDOM_STATE),
    }

    print("\n--- Sınıflandırma Modelleri: 5-Katlı CV ve Nihai Test Sonuçları ---")
    clf_summary = []
    cms = {}

    for name, clf in models.items():
        pipe = Pipeline([("pre", make_preprocessor(num_cols, cat_cols)), ("clf", clf)])
        cv_res = cross_validate(pipe, X_train, y_train, cv=skf, scoring=scoring, return_train_score=True, n_jobs=-1)

        # Yalnız tüm eğitim kümesinde yeniden eğitip kilitli test kümesinde son değerlendirme
        pipe.fit(X_train, y_train)
        y_pred_tr = pipe.predict(X_train)
        y_pred_te = pipe.predict(X_test)
        y_prob_te = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else None

        cm = confusion_matrix(y_test, y_pred_te)
        cms[name] = cm

        row = {
            "model": name,
            "cv_f1": round(float(cv_res["test_f1"].mean()), 4),
            "cv_f1_std": round(float(cv_res["test_f1"].std()), 4),
            "cv_macro_f1": round(float(cv_res["test_f1_macro"].mean()), 4),
            "train_f1": round(float(f1_score(y_train, y_pred_tr, zero_division=0)), 4),
            "test_f1": round(float(f1_score(y_test, y_pred_te, zero_division=0)), 4),
            "train_macro_f1": round(float(f1_score(y_train, y_pred_tr, average="macro", zero_division=0)), 4),
            "test_macro_f1": round(float(f1_score(y_test, y_pred_te, average="macro", zero_division=0)), 4),
            "train_acc": round(float(accuracy_score(y_train, y_pred_tr)), 4),
            "test_acc": round(float(accuracy_score(y_test, y_pred_te)), 4),
            "test_precision": round(float(precision_score(y_test, y_pred_te, zero_division=0)), 4),
            "test_recall": round(float(recall_score(y_test, y_pred_te, zero_division=0)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, y_prob_te)), 4) if y_prob_te is not None else None,
            "confusion_matrix_test": cm.tolist(),
        }
        clf_summary.append(row)
        print(
            f"  {name:35s} | CV_F1={row['cv_f1']:.4f} | Tr_F1={row['train_f1']:.4f} | Te_F1={row['test_f1']:.4f} "
            f"| MacF1={row['test_macro_f1']:.4f} | Acc={row['test_acc']:.4f} | P={row['test_precision']:.4f} | R={row['test_recall']:.4f}"
        )

    # Karmaşıklık Matrisleri Grafiği (4 ana model)
    selected_cm_names = [
        "Baseline (En Sık Sınıf)",
        "Logistic Regression",
        "Random Forest (Düzenlileştirilmiş)",
        "ANN (MLP: 128-64, α=0.1, ES)",
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.0))
    for ax, name in zip(axes, selected_cm_names):
        cm = cms[name]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Ödendi (0)", "Temerrüt (1)"],
            yticklabels=["Ödendi (0)", "Temerrüt (1)"],
            ax=ax,
            annot_kws={"size": 11, "weight": "bold"},
        )
        ax.set_title(name, fontsize=10, fontweight="bold")
        ax.set_xlabel("Tahmin")
        ax.set_ylabel("Gerçek")
    plt.suptitle("Test Kümesi Karmaşıklık Matrisleri (n = 6.482)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_clf_confusion_matrices.png", bbox_inches="tight")
    plt.close()

    # Sınıflandırma Model Karşılaştırma Grafiği (CV vs Eğitim vs Test F1)
    fig, ax = plt.subplots(figsize=(11, 5.4))
    m_names = [r["model"] for r in clf_summary]
    x = np.arange(len(m_names))
    w = 0.25
    ax.bar(x - w, [r["cv_f1"] for r in clf_summary], w, label="CV F1 (5-Katlı)", color="#2b7bba")
    ax.bar(x, [r["train_f1"] for r in clf_summary], w, label="Eğitim F1", color="#66c2a5")
    ax.bar(x + w, [r["test_f1"] for r in clf_summary], w, label="Test F1", color="#d95f02")
    for idx, r in enumerate(clf_summary):
        ax.text(idx + w, r["test_f1"] + 0.015, f"{r['test_f1']:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(m_names, rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0, 1.09)
    ax.set_ylabel("Pozitif Sınıf (Temerrüt=1) F1 Skoru")
    ax.set_title("Sınıflandırma Modelleri Karşılaştırması (CV, Eğitim ve Test F1)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_clf_model_comparison.png", bbox_inches="tight")
    plt.close()

    return {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "ann_hyperparameter_study": ann_results,
        "models": clf_summary,
    }


def run_regression(df: pd.DataFrame, num_cols: list[str], cat_cols: list[str]) -> dict:
    """Bölüm 3.2: Regresyon (y = loan_int_rate) deneyleri."""
    print("\n" + "=" * 72)
    print("BÖLÜM 3: REGRESYON (Hedef: loan_int_rate)")
    print("=" * 72)

    # Hedefi eksik gözlemler asla doldurulmaz; yalnız regresyon görevinde çıkarılır
    df_reg = df.dropna(subset=["loan_int_rate"]).reset_index(drop=True)
    X = df_reg[num_cols + cat_cols].copy()
    y = df_reg["loan_int_rate"].astype(float).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )
    print(f"Regresyon toplam gözlem: {len(df_reg)} | Eğitim: {len(X_train)} | Test: {len(X_test)}")

    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Ridge alpha seçimi (yalnız eğitim CV üzerinde)
    ridge_alpha_cv = {}
    for a in [0.1, 1.0, 10.0, 100.0]:
        p = Pipeline([("pre", make_preprocessor(num_cols, cat_cols)), ("reg", Ridge(alpha=a, random_state=RANDOM_STATE))])
        res = cross_validate(p, X_train, y_train, cv=kf, scoring="neg_root_mean_squared_error", n_jobs=-1)
        ridge_alpha_cv[str(a)] = round(float(-res["test_score"].mean()), 4)
    best_alpha = float(min(ridge_alpha_cv, key=ridge_alpha_cv.get))
    print(f"Ridge alpha CV (RMSE): {ridge_alpha_cv} -> Seçilen alpha={best_alpha}")

    models = {
        "Baseline (Ortalama)": DummyRegressor(strategy="mean"),
        f"Ridge (α={best_alpha})": Ridge(alpha=best_alpha, random_state=RANDOM_STATE),
        "Random Forest (Kısıtsız)": RandomForestRegressor(n_estimators=150, max_depth=None, random_state=RANDOM_STATE, n_jobs=-1),
        "Random Forest (Düzenlileştirilmiş)": RandomForestRegressor(n_estimators=150, max_depth=10, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1),
        "ANN (MLP: 64-32, α=1e-3, ES)": MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=300, early_stopping=True, random_state=RANDOM_STATE),
    }

    reg_summary = []
    test_preds = {}

    print("\n--- Regresyon Modelleri: 5-Katlı CV ve Eğitim / Test Sonuçları ---")
    for name, reg in models.items():
        pipe = Pipeline([("pre", make_preprocessor(num_cols, cat_cols)), ("reg", reg)])
        cv_res = cross_validate(
            pipe, X_train, y_train, cv=kf,
            scoring=["neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"],
            return_train_score=True, n_jobs=-1
        )
        pipe.fit(X_train, y_train)
        pred_tr = pipe.predict(X_train)
        pred_te = pipe.predict(X_test)
        test_preds[name] = pred_te

        mse_tr = mean_squared_error(y_train, pred_tr)
        mse_te = mean_squared_error(y_test, pred_te)
        row = {
            "model": name,
            "cv_rmse": round(float(-cv_res["test_neg_root_mean_squared_error"].mean()), 4),
            "cv_rmse_std": round(float(cv_res["test_neg_root_mean_squared_error"].std()), 4),
            "train_mae": round(float(mean_absolute_error(y_train, pred_tr)), 4),
            "test_mae": round(float(mean_absolute_error(y_test, pred_te)), 4),
            "train_mse": round(float(mse_tr), 4),
            "test_mse": round(float(mse_te), 4),
            "train_rmse": round(float(np.sqrt(mse_tr)), 4),
            "test_rmse": round(float(np.sqrt(mse_te)), 4),
            "train_r2": round(float(r2_score(y_train, pred_tr)), 4),
            "test_r2": round(float(r2_score(y_test, pred_te)), 4),
            "train_mape_pct": round(float(mean_absolute_percentage_error(y_train, pred_tr) * 100), 2),
            "test_mape_pct": round(float(mean_absolute_percentage_error(y_test, pred_te) * 100), 2),
        }
        reg_summary.append(row)
        print(
            f"  {name:35s} | CV_RMSE={row['cv_rmse']:.4f} | RMSE(Tr/Te)={row['train_rmse']:.4f}/{row['test_rmse']:.4f} "
            f"| MAE={row['train_mae']:.4f}/{row['test_mae']:.4f} | R²={row['train_r2']:.4f}/{row['test_r2']:.4f} "
            f"| MAPE={row['train_mape_pct']:.2f}%/{row['test_mape_pct']:.2f}%"
        )

    # Alan & Sızıntı Duyarlılık Kontrolü: loan_grade çıkarıldığında Ridge performansı
    cat_no_grade = [c for c in cat_cols if c != "loan_grade"]
    pipe_ng = Pipeline([
        ("pre", make_preprocessor(num_cols, cat_no_grade)),
        ("reg", Ridge(alpha=1.0, random_state=RANDOM_STATE))
    ])
    pipe_ng.fit(X_train[num_cols + cat_no_grade], y_train)
    pred_ng_te = pipe_ng.predict(X_test[num_cols + cat_no_grade])
    sensitivity_no_grade = {
        "test_rmse": round(float(np.sqrt(mean_squared_error(y_test, pred_ng_te))), 4),
        "test_r2": round(float(r2_score(y_test, pred_ng_te)), 4),
    }
    print(f"  [Duyarlılık Kontrolü — loan_grade hariç Ridge] Test RMSE={sensitivity_no_grade['test_rmse']}, R²={sensitivity_no_grade['test_r2']}")

    # Grafik 1: Gerçek – Tahmin Saçılım Grafiği (En iyi 3 model: RF Düzenlileştirilmiş, Ridge, ANN)
    plot_models = [
        ("Random Forest (Düzenlileştirilmiş)", "#1b9e77"),
        (f"Ridge (α={best_alpha})", "#2b7bba"),
        ("ANN (MLP: 64-32, α=1e-3, ES)", "#d95f02"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    min_v, max_v = float(y_test.min()), float(y_test.max())
    for ax, (mname, col) in zip(axes, plot_models):
        yp = test_preds[mname]
        r2 = r2_score(y_test, yp)
        rmse = np.sqrt(mean_squared_error(y_test, yp))
        ax.scatter(y_test, yp, alpha=0.22, s=14, color=col, edgecolors="none")
        ax.plot([min_v, max_v], [min_v, max_v], "r--", linewidth=1.8, label="İdeal Doğru (y = x)")
        ax.set_title(f"{mname}\nTest RMSE = {rmse:.3f} | R² = {r2:.4f}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Gerçek Faiz Oranı (%)")
        ax.set_ylabel("Tahmin Edilen Faiz Oranı (%)")
        ax.legend(loc="upper left", fontsize=8.5)
    plt.suptitle("Regresyon: Gerçek – Tahmin (Actual vs Predicted) Karşılaştırması (Test Kümesi)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_reg_actual_vs_predicted.png", bbox_inches="tight")
    plt.close()

    # Grafik 2: Eğitim vs Test RMSE (Aşırı Uyum Teşhisi) + Kalıntı Dağılımı
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))

    # Sol: RMSE karşılaştırması
    ax = axes[0]
    m_names = [r["model"] for r in reg_summary]
    x = np.arange(len(m_names))
    w = 0.26
    ax.bar(x - w, [r["cv_rmse"] for r in reg_summary], w, label="CV RMSE", color="#2b7bba")
    ax.bar(x, [r["train_rmse"] for r in reg_summary], w, label="Eğitim RMSE", color="#66c2a5")
    ax.bar(x + w, [r["test_rmse"] for r in reg_summary], w, label="Test RMSE", color="#d95f02")
    for idx, r in enumerate(reg_summary):
        ax.text(idx + w, r["test_rmse"] + 0.06, f"{r['test_rmse']:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(m_names, rotation=18, ha="right", fontsize=8.5)
    ax.set_ylim(0, 3.65)
    ax.set_ylabel("RMSE (Düşük Daha İyi)")
    ax.set_title("Regresyon Modelleri RMSE ve Aşırı Uyum Karşılaştırması")
    ax.legend()

    # Sağ: En iyi modelin (RF Düzenlileştirilmiş) kalıntı dağılımı
    ax = axes[1]
    best_pred = test_preds["Random Forest (Düzenlileştirilmiş)"]
    residuals = y_test - best_pred
    sns.histplot(residuals, bins=40, kde=True, color="#1b9e77", ax=ax)
    ax.axvline(0, color="red", linestyle="--", linewidth=1.6, label="Sıfır Hata")
    ax.set_title(f"Kalıntı (Hata) Dağılımı — RF (Düzenlileştirilmiş)\nOrt={residuals.mean():.3f}, SS={residuals.std():.3f}")
    ax.set_xlabel("Kalıntı (Gerçek − Tahmin, % puan)")
    ax.set_ylabel("Frekans")
    ax.legend()

    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_reg_residuals_and_comparison.png", bbox_inches="tight")
    plt.close()

    return {
        "n_total": int(len(df_reg)),
        "n_dropped_missing_target": int(len(df) - len(df_reg)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "ridge_alpha_cv_rmse": ridge_alpha_cv,
        "models": reg_summary,
        "sensitivity_without_loan_grade_ridge": sensitivity_no_grade,
    }


def run_clustering(df: pd.DataFrame, num_cols: list[str]) -> dict:
    """Bölüm 3.3: Kümeleme (Gözetimsiz — yalnız sayısal özellikler, hedefler tamamen hariç)."""
    print("\n" + "=" * 72)
    print("BÖLÜM 4: KÜMELEME (Gözetimsiz — Hedefler Tamamen Hariç)")
    print("=" * 72)

    X_num = df[num_cols].copy()
    imp = SimpleImputer(strategy="median")
    X_imp = pd.DataFrame(imp.fit_transform(X_num), columns=num_cols, index=df.index)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imp)

    # Ölçeklemenin gerekliliğini göstermek için ölçeklenmemiş K-Means (k=4)
    km_unscaled = KMeans(n_clusters=4, n_init=10, random_state=RANDOM_STATE)
    labels_unscaled = km_unscaled.fit_predict(X_imp)
    unscaled_counts = pd.Series(labels_unscaled).value_counts().sort_index().to_dict()
    unscaled_income_means = X_imp.assign(c=labels_unscaled).groupby("c")["person_income"].mean().round(1).to_dict()
    print(f"Ölçeksiz K-Means (k=4) küme büyüklükleri: {unscaled_counts}")
    print(f"Ölçeksiz K-Means (k=4) ortalama gelirler : {unscaled_income_means}")

    # k = 2..8 için Dirsek (Inertia) ve Silhouette Skoru
    rng = np.random.RandomState(RANDOM_STATE)
    sil_sample_idx = rng.choice(len(X_scaled), size=10000, replace=False)

    k_metrics = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        lbls = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled[sil_sample_idx], lbls[sil_sample_idx]))
        k_metrics.append({"k": k, "inertia": round(float(km.inertia_), 1), "silhouette": round(sil, 4)})
        print(f"  k={k} | Inertia={km.inertia_:10.1f} | Silhouette={sil:.4f}")

    # Seçilen k = 4
    chosen_k = 4
    km_final = KMeans(n_clusters=chosen_k, n_init=20, random_state=RANDOM_STATE)
    labels_final = km_final.fit_predict(X_scaled)
    final_sil = float(silhouette_score(X_scaled[sil_sample_idx], labels_final[sil_sample_idx]))

    # Küme profilleri (YALNIZ X özellikleri — hedeflere bakılmaz!)
    prof_df = X_imp.assign(cluster=labels_final)
    counts = prof_df["cluster"].value_counts().sort_index()
    means = prof_df.groupby("cluster")[num_cols].mean().round(2)
    z_means = pd.DataFrame(X_scaled, columns=num_cols).assign(cluster=labels_final).groupby("cluster").mean().round(2)

    home_ct = pd.crosstab(labels_final, df["person_home_ownership"], normalize="index").mul(100).round(1)
    grade_ct = pd.crosstab(labels_final, df["loan_grade"], normalize="index").mul(100).round(1)

    print(f"\nSeçilen k={chosen_k} (Silhouette={final_sil:.4f}) Küme Profilleri:")
    prof_print = means.copy()
    prof_print.insert(0, "n", counts)
    prof_print.insert(1, "pct", (counts / len(df) * 100).round(1))
    print(prof_print)

    # Grafik 1: Elbow (Dirsek) ve Silhouette
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ks = [m["k"] for m in k_metrics]
    inertias = [m["inertia"] for m in k_metrics]
    sils = [m["silhouette"] for m in k_metrics]

    ax = axes[0]
    ax.plot(ks, inertias, "o-", color="#2b7bba", linewidth=2.2, markersize=7)
    ax.axvline(chosen_k, color="#d95f02", linestyle="--", linewidth=1.6, label=f"Seçilen k = {chosen_k}")
    ax.set_title("Dirsek Yöntemi (Elbow — Inertia)")
    ax.set_xlabel("Küme Sayısı (k)")
    ax.set_ylabel("Küme İçi Kareler Toplamı (Inertia)")
    ax.set_xticks(ks)
    ax.legend()

    ax = axes[1]
    ax.plot(ks, sils, "s-", color="#1b9e77", linewidth=2.2, markersize=7)
    ax.axvline(chosen_k, color="#d95f02", linestyle="--", linewidth=1.6, label=f"Seçilen k = {chosen_k} (Sil = {final_sil:.3f})")
    ax.set_title("Silhouette Skoru Karşılaştırması")
    ax.set_xlabel("Küme Sayısı (k)")
    ax.set_ylabel("Ortalama Silhouette Skoru")
    ax.set_xticks(ks)
    ax.legend()

    plt.suptitle("K-Means Küme Sayısı Seçimi (Ölçeklenmiş Sayısal Özellikler)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "07_clu_elbow_and_silhouette.png", bbox_inches="tight")
    plt.close()

    # Grafik 2: Ölçeksiz vs Ölçekli PCA 2B Küme Görselleştirmesi
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    evr = pca.explained_variance_ratio_ * 100

    # Görsel netlik için 6.000 rastgele nokta
    viz_idx = rng.choice(len(X_scaled), size=6000, replace=False)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    palette = sns.color_palette("Set2", n_colors=4)

    ax = axes[0]
    for c in range(4):
        m = labels_unscaled[viz_idx] == c
        ax.scatter(X_pca[viz_idx][m, 0], X_pca[viz_idx][m, 1], s=12, alpha=0.55, color=palette[c], label=f"Küme {c} (n={unscaled_counts[c]:,})")
    ax.set_title("Ölçekleme YOK (Yalnız Gelir Baskın — Bozuk Ayrışma)")
    ax.set_xlabel(f"PCA 1 (%{evr[0]:.1f} varyans)")
    ax.set_ylabel(f"PCA 2 (%{evr[1]:.1f} varyans)")
    ax.set_xlim(-4, 9)
    ax.set_ylim(-4, 8)
    ax.legend(fontsize=8.5, markerscale=1.6)

    ax = axes[1]
    for c in range(4):
        m = labels_final[viz_idx] == c
        ax.scatter(X_pca[viz_idx][m, 0], X_pca[viz_idx][m, 1], s=12, alpha=0.55, color=palette[c], label=f"Küme {c} (n={int(counts[c]):,})")
    ax.set_title("StandardScaler Sonrası (Dengeli ve Anlamlı 4 Segment)")
    ax.set_xlabel(f"PCA 1 (%{evr[0]:.1f} varyans)")
    ax.set_ylabel(f"PCA 2 (%{evr[1]:.1f} varyans)")
    ax.set_xlim(-4, 9)
    ax.set_ylim(-4, 8)
    ax.legend(fontsize=8.5, markerscale=1.6)

    plt.suptitle("Ölçeklemenin K-Means (k=4) Kümelemesine Etkisi (PCA 2B Projeksiyonu)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "08_clu_unscaled_vs_scaled_and_pca.png", bbox_inches="tight")
    plt.close()

    # Grafik 3: Küme Profilleri Isı Haritası (Standartlaştırılmış z-skoru ortalamaları)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ax = axes[0]
    sns.heatmap(
        z_means,
        annot=True,
        fmt="+.2f",
        cmap="RdBu_r",
        center=0,
        linewidths=0.5,
        ax=ax,
        annot_kws={"size": 10, "weight": "bold"},
    )
    ax.set_title("Küme Merkezleri (Standartlaştırılmış Z-Skoru Ortalamaları)")
    ax.set_ylabel("Küme")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=22, ha="right")

    ax = axes[1]
    home_ct[["MORTGAGE", "RENT", "OWN", "OTHER"]].plot(
        kind="bar", stacked=True, color=["#2b7bba", "#d95f02", "#1b9e77", "#999999"], ax=ax, edgecolor="white"
    )
    ax.set_title("Kümelere Göre Ev Sahipliği Dağılımı (%)")
    ax.set_xlabel("Küme")
    ax.set_ylabel("Yüzde (%)")
    ax.set_xticklabels([f"Küme {i}" for i in range(4)], rotation=0)
    ax.legend(title="Ev Sahipliği", bbox_to_anchor=(1.02, 1), loc="upper left")

    plt.suptitle("K-Means (k=4) Müşteri Segmentlerinin Alan Profili", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "09_clu_cluster_profiles.png", bbox_inches="tight")
    plt.close()

    cluster_profiles = {}
    for c in range(chosen_k):
        cluster_profiles[str(c)] = {
            "count": int(counts[c]),
            "pct": round(float(counts[c] / len(df) * 100), 1),
            "means": means.loc[c].to_dict(),
            "z_means": z_means.loc[c].to_dict(),
            "home_ownership_pct": home_ct.loc[c].to_dict(),
            "top_loan_grades_pct": grade_ct.loc[c].sort_values(ascending=False).head(3).to_dict(),
        }

    return {
        "chosen_k": chosen_k,
        "final_silhouette": round(final_sil, 4),
        "pca_explained_variance_pct": [round(float(evr[0]), 2), round(float(evr[1]), 2)],
        "unscaled_k4_counts": {str(k): int(v) for k, v in unscaled_counts.items()},
        "unscaled_k4_income_means": {str(k): float(v) for k, v in unscaled_income_means.items()},
        "k_search_metrics": k_metrics,
        "cluster_profiles": cluster_profiles,
    }


def save_markdown_tables(results: dict) -> None:
    """Ödev şablonlarına birebir uygun özet tabloları Markdown olarak kaydeder."""
    lines = []
    lines.append("# BMM4111 Makine Öğrenmesi — Sonuç Tabloları Özeti\n")
    lines.append("## 1. Sınıflandırma Sonuç Tablosu (Hedef: `loan_status`, Birincil Ölçüt: Pozitif Sınıf F1)\n")
    lines.append("| Model | CV (F1) | Eğitim (F1) | Test (F1) | Test Macro-F1 | Test Accuracy | Test Precision | Test Recall | ROC-AUC |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in results["classification"]["models"]:
        auc = f"{r['test_roc_auc']:.4f}" if r["test_roc_auc"] is not None else "—"
        lines.append(
            f"| {r['model']} | {r['cv_f1']:.4f} ± {r['cv_f1_std']:.4f} | {r['train_f1']:.4f} | "
            f"{r['test_f1']:.4f} | {r['test_macro_f1']:.4f} | {r['test_acc']:.4f} | "
            f"{r['test_precision']:.4f} | {r['test_recall']:.4f} | {auc} |"
        )

    lines.append("\n## 2. ANN Mimari ve Hiperparametre Denemesi (5-Katlı Stratified CV)\n")
    lines.append("| ANN Konfigürasyonu | Eğitim F1 (CV) | Doğrulama (CV) F1 | Eğitim−CV Farkı | CV Macro-F1 | CV Accuracy |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in results["classification"]["ann_hyperparameter_study"]:
        lines.append(
            f"| {r['config']} | {r['train_f1']:.4f} | {r['cv_f1']:.4f} ± {r['cv_f1_std']:.4f} | "
            f"{r['gap_f1']:+.4f} | {r['cv_macro_f1']:.4f} | {r['cv_acc']:.4f} |"
        )

    lines.append("\n## 3. Regresyon Sonuç Tablosu (Hedef: `loan_int_rate`, Hücreler: Eğitim / Test)\n")
    lines.append("| Model | CV (RMSE) | MAE (Eğt / Test) | MSE (Eğt / Test) | RMSE (Eğt / Test) | R² (Eğt / Test) | MAPE % (Eğt / Test) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in results["regression"]["models"]:
        lines.append(
            f"| {r['model']} | {r['cv_rmse']:.4f} | {r['train_mae']:.3f} / {r['test_mae']:.3f} | "
            f"{r['train_mse']:.3f} / {r['test_mse']:.3f} | {r['train_rmse']:.3f} / {r['test_rmse']:.3f} | "
            f"{r['train_r2']:.4f} / {r['test_r2']:.4f} | {r['train_mape_pct']:.2f}% / {r['test_mape_pct']:.2f}% |"
        )

    lines.append("\n## 4. Kümeleme Profilleri (K-Means, k = 4, StandardScaler Sonrası)\n")
    lines.append("| Küme | Gözlem (%) | Yaş | Gelir ($) | Çalışma (Yıl) | Kredi Tutarı ($) | Borç/Gelir | Kredi Geçmişi (Yıl) | İpotekli (%) | Kiracı (%) |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for cid, p in results["clustering"]["cluster_profiles"].items():
        m = p["means"]
        h = p["home_ownership_pct"]
        lines.append(
            f"| Küme {cid} | {p['count']:,} (%{p['pct']:.1f}) | {m['person_age']:.1f} | "
            f"{m['person_income']:,.0f} | {m['person_emp_length']:.1f} | {m['loan_amnt']:,.0f} | "
            f"{m['loan_percent_income']:.2f} | {m['cb_person_cred_hist_length']:.1f} | "
            f"%{h.get('MORTGAGE', 0):.1f} | %{h.get('RENT', 0):.1f} |"
        )

    (RES_DIR / "summary_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    df_raw = load_dataset()
    df_clean, eda_summary = run_eda_and_cleaning(df_raw)
    num_cols = eda_summary["num_cols"]
    cat_cols = eda_summary["cat_cols"]

    clf_results = run_classification(df_clean, num_cols, cat_cols)
    reg_results = run_regression(df_clean, num_cols, cat_cols)
    clu_results = run_clustering(df_clean, num_cols)

    all_results = {
        "random_state": RANDOM_STATE,
        "eda": eda_summary,
        "classification": clf_results,
        "regression": reg_results,
        "clustering": clu_results,
    }

    (RES_DIR / "metrics_summary.json").write_text(
        json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    save_markdown_tables(all_results)

    print("\n" + "=" * 72)
    print("TÜM DENEYLER, GRAFİKLER VE ÖZET TABLOLAR BAŞARIYLA TAMAMLANDI!")
    print(f"Grafikler : {FIG_DIR}")
    print(f"Sonuçlar  : {RES_DIR}")
    print("=" * 72)


if __name__ == "__main__":
    main()
