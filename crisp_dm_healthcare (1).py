"""
CRISP-DM end-to-end: Klasifikasi Medical Condition (6 kelas) - Healthcare Dataset
=================================================================================
Dataset : https://www.kaggle.com/datasets/prasad22/healthcare-dataset
          (file: healthcare_dataset.csv, 55.500 baris x 15 kolom)

Cara pakai:
    pip install pandas numpy scikit-learn scipy matplotlib seaborn joblib
    1) Download healthcare_dataset.csv dari Kaggle, taruh di folder yang sama
       dengan script ini (atau: pip install kagglehub -> script mengunduh otomatis)
    2) python crisp_dm_healthcare.py

Semua output (PNG, CSV, TXT, model) tersimpan di folder ./output_healthcare
"""

import os
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
DATA_FILE = "healthcare_dataset.csv"
OUT = "output_healthcare"
os.makedirs(OUT, exist_ok=True)
sns.set_theme(style="whitegrid")

log_lines = []


def log(text=""):
    print(text)
    log_lines.append(str(text))


def header(title):
    log("\n" + "=" * 72)
    log(title)
    log("=" * 72)


# ======================================================================
# FASE 1 - BUSINESS UNDERSTANDING
# ======================================================================
header("FASE 1: BUSINESS UNDERSTANDING")
log("""Tujuan bisnis     : Membantu rumah sakit memperkirakan kondisi medis pasien
                    dari data administrasi/demografi untuk perencanaan sumber daya.
Tujuan data mining: Klasifikasi multikelas -> Medical Condition
                    (Arthritis, Asthma, Cancer, Diabetes, Hypertension, Obesity).
Kriteria sukses   : Accuracy dan F1-macro di data uji SIGNIFIKAN lebih tinggi
                    dari baseline (tebakan acak/kelas mayoritas, sekitar 16-17%).
Metode            : Logistic Regression, KNN, Random Forest, Hist. Gradient Boosting
                    -> pilih terbaik -> tuning (GridSearchCV) -> evaluasi jujur.""")


# ======================================================================
# FASE 2 - DATA UNDERSTANDING
# ======================================================================
header("FASE 2: DATA UNDERSTANDING")


def load_data():
    path = DATA_FILE
    if not os.path.exists(path):
        try:
            import kagglehub
            folder = kagglehub.dataset_download("prasad22/healthcare-dataset")
            path = os.path.join(folder, "healthcare_dataset.csv")
        except Exception as e:
            raise SystemExit(
                f"File '{DATA_FILE}' tidak ditemukan dan unduh otomatis gagal ({e}).\n"
                "Download manual dari Kaggle (prasad22/healthcare-dataset) "
                "lalu taruh di folder script ini.")
    log(f"Sumber data: {path}")
    return pd.read_csv(path)


df = load_data()
df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
df["date_of_admission"] = pd.to_datetime(df["date_of_admission"])
df["discharge_date"] = pd.to_datetime(df["discharge_date"])
df["length_of_stay"] = (df["discharge_date"] - df["date_of_admission"]).dt.days

TARGET = "medical_condition"
raw_shape = df.shape
log(f"Ukuran data : {raw_shape[0]:,} baris x {raw_shape[1]} kolom")
log("\nTipe data:")
log(df.dtypes.to_string())

num_desc = df.select_dtypes(include="number").describe().T.round(2)
log("\nStatistik deskriptif (numerik):")
log(num_desc.to_string())
num_desc.to_csv(f"{OUT}/02_statistik_deskriptif.csv")

miss = (df.isna().mean() * 100).round(2)
log(f"\nTotal missing value: {int(df.isna().sum().sum())}")
miss.to_csv(f"{OUT}/02_missing_value.csv", header=["persen_missing"])

dup_raw = int(df.duplicated().sum())
log(f"Duplikat EXACT (apa adanya): {dup_raw}")

# Cek duplikat tersembunyi: nama berbeda huruf besar/kecil
tmp = df.copy()
tmp["name"] = tmp["name"].astype(str).str.strip().str.title()
dup_norm = int(tmp.duplicated().sum())
log(f"Duplikat SETELAH nama dinormalisasi (title-case): {dup_norm}")
log(f"  -> {dup_norm - dup_raw} duplikat tambahan 'tersembunyi' oleh perbedaan huruf besar/kecil")

log("\nAnomali nilai:")
log(f"  billing_amount <= 0 : {(df['billing_amount'] <= 0).sum()} baris")
log(f"  length_of_stay < 0  : {(df['length_of_stay'] < 0).sum()} baris")
log(f"  Rentang tanggal masuk: {df['date_of_admission'].min().date()} s/d "
    f"{df['date_of_admission'].max().date()}")

log("\nDistribusi target:")
dist = df[TARGET].value_counts()
log(dist.to_string())
log(f"Rasio kelas min/max: {dist.min() / dist.max():.3f}")
dist.to_csv(f"{OUT}/02_distribusi_target.csv", header=["jumlah"])

# --- Uji asosiasi fitur vs target (menjawab: apakah ada sinyal?)
assoc = []
for c in ["gender", "blood_type", "insurance_provider", "admission_type",
          "test_results", "medication"]:
    chi2, p, _, _ = stats.chi2_contingency(pd.crosstab(df[c], df[TARGET]))
    assoc.append({"fitur": c, "uji": "Chi-square", "statistik": chi2, "p_value": p})
for c in ["age", "billing_amount", "room_number", "length_of_stay"]:
    groups = [g[c].dropna().values for _, g in df.groupby(TARGET)]
    f, p = stats.f_oneway(*groups)
    assoc.append({"fitur": c, "uji": "ANOVA", "statistik": f, "p_value": p})
assoc = pd.DataFrame(assoc).round(4)
assoc["signifikan_(p<0.05)"] = assoc["p_value"] < 0.05
log("\nUji asosiasi fitur vs target:")
log(assoc.to_string(index=False))
assoc.to_csv(f"{OUT}/02_uji_asosiasi.csv", index=False)

# --- Visualisasi
fig, ax = plt.subplots(figsize=(8, 4))
dist.sort_values().plot.barh(ax=ax, color=sns.color_palette("husl", len(dist)))
ax.set_title("Distribusi Medical Condition")
ax.set_xlabel("Jumlah")
plt.tight_layout()
plt.savefig(f"{OUT}/02_distribusi_target.png", dpi=150)
plt.close()

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
sns.boxplot(data=df, x=TARGET, y="age", ax=axes[0, 0])
axes[0, 0].set_title("Umur per Kondisi")
axes[0, 0].tick_params(axis="x", rotation=40)
sns.boxplot(data=df, x=TARGET, y="billing_amount", ax=axes[0, 1])
axes[0, 1].set_title("Billing per Kondisi")
axes[0, 1].tick_params(axis="x", rotation=40)
sns.histplot(df["billing_amount"], bins=50, ax=axes[1, 0])
axes[1, 0].set_title("Distribusi Billing (perhatikan nilai negatif)")
pd.crosstab(df["admission_type"], df[TARGET], normalize="index").plot(
    kind="bar", stacked=True, ax=axes[1, 1])
axes[1, 1].set_title("Proporsi Kondisi per Admission Type")
axes[1, 1].tick_params(axis="x", rotation=0)
axes[1, 1].legend(fontsize=7, bbox_to_anchor=(1.02, 1))
plt.tight_layout()
plt.savefig(f"{OUT}/02_eksplorasi.png", dpi=150)
plt.close()

corr = df[["age", "billing_amount", "room_number", "length_of_stay"]].corr()
fig, ax = plt.subplots(figsize=(6, 4.5))
sns.heatmap(corr, annot=True, fmt=".3f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
ax.set_title("Korelasi Fitur Numerik")
plt.tight_layout()
plt.savefig(f"{OUT}/02_korelasi.png", dpi=150)
plt.close()

log("""
Temuan penting untuk laporan:
 - Tidak ada missing value, tetapi ada masalah KUALITAS data: huruf nama tidak
   konsisten (mis. 'bObBy JacKsOn'), duplikat tersembunyi, billing negatif.
 - Kelas target seimbang -> accuracy dan F1-macro sama-sama layak dipakai.
 - Lihat tabel uji asosiasi: jika sebagian besar p-value > 0.05, fitur tidak
   punya hubungan statistik dengan target (dataset ini sintetis).""")


# ======================================================================
# FASE 3 - DATA PREPARATION
# ======================================================================
header("FASE 3: DATA PREPARATION")
data = df.copy()

# 3.1 Standarisasi teks (data cleansing)
for c in ["name", "doctor", "hospital"]:
    data[c] = data[c].astype(str).str.strip().str.title()
for c in ["gender", "blood_type", "insurance_provider", "admission_type",
          "test_results", "medication", TARGET]:
    data[c] = data[c].astype(str).str.strip()
log("3.1 Standarisasi teks: strip spasi + title-case pada name/doctor/hospital")

# 3.2 Hapus duplikat (setelah teks distandarkan)
n0 = len(data)
data = data.drop_duplicates().reset_index(drop=True)
log(f"3.2 Hapus duplikat: {n0 - len(data):,} baris dihapus -> sisa {len(data):,} baris")

# 3.3 Nilai tidak valid -> NaN (akan diimputasi)
bad_bill = (data["billing_amount"] <= 0).sum()
data.loc[data["billing_amount"] <= 0, "billing_amount"] = np.nan
bad_los = (data["length_of_stay"] < 0).sum()
data.loc[data["length_of_stay"] < 0, "length_of_stay"] = np.nan
log(f"3.3 Nilai tidak valid dijadikan NaN: billing<=0 ({bad_bill}), LOS<0 ({bad_los})")

# 3.4 Feature engineering
data["admission_month"] = data["date_of_admission"].dt.month
data["admission_dayofweek"] = data["date_of_admission"].dt.dayofweek
data["admission_year"] = data["date_of_admission"].dt.year
data["billing_per_day"] = data["billing_amount"] / data["length_of_stay"].clip(lower=1)
log("3.4 Fitur baru: admission_month, admission_dayofweek, admission_year, billing_per_day")

# 3.5 Seleksi fitur
drop_cols = ["name", "doctor", "hospital",            # identitas / kardinalitas tinggi
             "room_number",                           # mirip ID, bukan fitur klinis
             "medication",                            # potensi leakage (obat diberikan SETELAH diagnosis)
             "date_of_admission", "discharge_date"]   # sudah diturunkan jadi fitur lain
log(f"3.5 Kolom dibuang: {drop_cols}")

le = LabelEncoder()
y = le.fit_transform(data[TARGET])
class_names = list(le.classes_)
X = data.drop(columns=drop_cols + [TARGET])

num_cols = ["age", "billing_amount", "length_of_stay", "admission_month",
            "admission_dayofweek", "admission_year", "billing_per_day"]
cat_cols = ["gender", "blood_type", "insurance_provider", "admission_type", "test_results"]
X = X[num_cols + cat_cols]

# 3.6 Split SEBELUM imputasi/scaling (hindari data leakage)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)
log(f"3.6 Split stratified 80/20 -> train={len(X_train):,}, test={len(X_test):,}")

# 3.7 Outlier: winsorizing persentil 1 & 99 (dihitung dari TRAIN)
for c in ["billing_amount", "billing_per_day", "length_of_stay"]:
    lo, hi = X_train[c].quantile([0.01, 0.99])
    X_train[c] = X_train[c].clip(lo, hi)
    X_test[c] = X_test[c].clip(lo, hi)
log("3.7 Outlier: winsorizing persentil 1-99 pada billing_amount, billing_per_day, length_of_stay")

miss_tbl = pd.DataFrame({"missing_sebelum_imputasi": X_train.isna().sum(),
                         "missing_sesudah_imputasi": 0})
miss_tbl.to_csv(f"{OUT}/03_missing_before_after.csv")


def make_preprocessor(scale=True):
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler() if scale else "passthrough"),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([("num", num_pipe, num_cols),
                              ("cat", cat_pipe, cat_cols)])


log("3.8 Imputasi: numerik=median, kategorikal=modus | Encoding: One-Hot")
log("3.9 Scaling: StandardScaler pada fitur numerik (dibandingkan di Fase 4)")

tmp_imp = SimpleImputer(strategy="median").fit(X_train[num_cols])
raw_num = pd.DataFrame(tmp_imp.transform(X_train[num_cols]), columns=num_cols)
scaled_num = pd.DataFrame(StandardScaler().fit_transform(raw_num), columns=num_cols)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
raw_num.boxplot(ax=axes[0], rot=45)
axes[0].set_title("Sebelum Scaling")
scaled_num.boxplot(ax=axes[1], rot=45)
axes[1].set_title("Sesudah StandardScaler")
plt.tight_layout()
plt.savefig(f"{OUT}/03_scaling_before_after.png", dpi=150)
plt.close()


# ======================================================================
# FASE 4 - MODELING
# ======================================================================
header("FASE 4: MODELING")
cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

majority = np.bincount(y_train).max() / len(y_train)
log(f"4.1 Baseline kelas mayoritas = {majority:.4f} | tebakan acak = {1/len(class_names):.4f}")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
    "KNN": KNeighborsClassifier(n_neighbors=15),
    "Random Forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=20,
                                            max_depth=12, random_state=SEED, n_jobs=-1),
    "Hist Gradient Boosting": HistGradientBoostingClassifier(random_state=SEED),
}

rows = []
log("\n4.2 Perbandingan model (5-fold CV, metrik F1-macro) tanpa vs dengan scaling:")
for name, model in models.items():
    for scale in (False, True):
        pipe = Pipeline([("prep", make_preprocessor(scale)), ("model", model)])
        sc = cross_val_score(pipe, X_train, y_train, cv=cv5,
                             scoring="f1_macro", n_jobs=1)
        rows.append({"model": name, "scaling": "Ya" if scale else "Tidak",
                     "cv_f1_macro": sc.mean(), "cv_std": sc.std()})
        log(f"   {name:<24} scaling={'Ya   ' if scale else 'Tidak'} "
            f"F1-macro = {sc.mean():.4f} (+/- {sc.std():.4f})")

cmp_df = pd.DataFrame(rows).round(4)
cmp_df.to_csv(f"{OUT}/04_perbandingan_model_scaling.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 4.5))
sns.barplot(data=cmp_df, x="model", y="cv_f1_macro", hue="scaling", ax=ax)
ax.axhline(1 / len(class_names), color="red", ls="--", label="Tebakan acak")
ax.set_ylim(0.10, 0.30)
ax.set_title("F1-macro CV: Tanpa vs Dengan Scaling")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT}/04_perbandingan_model_scaling.png", dpi=150)
plt.close()

best_name = (cmp_df[cmp_df["scaling"] == "Ya"]
             .sort_values("cv_f1_macro", ascending=False).iloc[0]["model"])
log(f"\n4.3 Model terbaik (CV F1-macro, dengan scaling): {best_name}")

param_grids = {
    "Logistic Regression": {"model__C": [0.01, 0.1, 1, 10]},
    "KNN": {"model__n_neighbors": [5, 15, 31, 51],
            "model__weights": ["uniform", "distance"]},
    # Batasi kedalaman & ukuran daun agar file model kecil (< 100 MB untuk GitHub)
    "Random Forest": {"model__max_depth": [5, 8, 12],
                      "model__min_samples_leaf": [20, 50, 100]},
    "Hist Gradient Boosting": {"model__learning_rate": [0.03, 0.1],
                               "model__max_depth": [3, None],
                               "model__max_iter": [100, 200]},
}

base_pipe = Pipeline([("prep", make_preprocessor(True)),
                      ("model", models[best_name])]).fit(X_train, y_train)

grid = GridSearchCV(
    Pipeline([("prep", make_preprocessor(True)), ("model", models[best_name])]),
    param_grids[best_name], cv=cv3, scoring="f1_macro", n_jobs=-1, refit=True)
grid.fit(X_train, y_train)
tuned = grid.best_estimator_

log(f"4.4 Tuning {best_name} (GridSearchCV, 3-fold, scoring=F1-macro)")
log(f"    Parameter terbaik: {grid.best_params_}")
log(f"    F1-macro CV terbaik: {grid.best_score_:.4f}")
pd.DataFrame(grid.cv_results_).sort_values("rank_test_score").head(10)[
    ["params", "mean_test_score", "std_test_score", "rank_test_score"]
].to_csv(f"{OUT}/04_hasil_tuning_top10.csv", index=False)


# ======================================================================
# FASE 5 - EVALUATION
# ======================================================================
header("FASE 5: EVALUATION (data uji)")


def evaluate(model, label):
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)
    return {
        "model": label,
        "acc_train": accuracy_score(y_train, model.predict(X_train)),
        "acc_test": accuracy_score(y_test, pred),
        "precision_macro": precision_score(y_test, pred, average="macro"),
        "recall_macro": recall_score(y_test, pred, average="macro"),
        "f1_macro": f1_score(y_test, pred, average="macro"),
        "roc_auc_ovr": roc_auc_score(y_test, proba, multi_class="ovr", average="macro"),
    }


dummy = Pipeline([("prep", make_preprocessor(True)),
                  ("model", DummyClassifier(strategy="stratified", random_state=SEED))
                  ]).fit(X_train, y_train)

res = pd.DataFrame([
    evaluate(dummy, "Baseline (dummy stratified)"),
    evaluate(base_pipe, f"{best_name} (sebelum tuning)"),
    evaluate(tuned, f"{best_name} (setelah tuning)"),
]).round(4)
log(res.to_string(index=False))
res.to_csv(f"{OUT}/05_evaluasi.csv", index=False)

pred_t = tuned.predict(X_test)
log("\nClassification report (model setelah tuning):")
log(classification_report(y_test, pred_t, target_names=class_names, digits=3))

# Uji signifikansi: apakah akurasi > kelas mayoritas?
k = int((pred_t == y_test).sum())
n = len(y_test)
test = stats.binomtest(k, n, p=majority, alternative="greater")
acc_test = k / n
log(f"Uji binomial: accuracy={acc_test:.4f} vs baseline mayoritas={majority:.4f} "
    f"-> p-value={test.pvalue:.4g}")
signif = test.pvalue < 0.05
pd.DataFrame([{"accuracy_test": acc_test, "baseline_mayoritas": majority,
               "p_value_binomial": test.pvalue, "signifikan_(p<0.05)": signif}]
             ).to_csv(f"{OUT}/05_uji_signifikansi.csv", index=False)

fig, ax = plt.subplots(figsize=(7.5, 6.5))
ConfusionMatrixDisplay.from_estimator(tuned, X_test, y_test,
                                      display_labels=class_names, cmap="Blues",
                                      xticks_rotation=45, ax=ax)
ax.set_title("Confusion Matrix (Model Tuned)")
plt.tight_layout()
plt.savefig(f"{OUT}/05_confusion_matrix.png", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(8, 4.5))
plot_df = res.melt(id_vars="model", value_vars=["acc_test", "f1_macro"])
sns.barplot(data=plot_df, x="model", y="value", hue="variable", ax=ax)
ax.axhline(1 / len(class_names), color="red", ls="--", label="Tebakan acak")
ax.tick_params(axis="x", rotation=15)
ax.set_title("Perbandingan Baseline vs Model")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT}/05_perbandingan_baseline.png", dpi=150)
plt.close()

perm = permutation_importance(tuned, X_test, y_test, n_repeats=5,
                              random_state=SEED, scoring="f1_macro", n_jobs=1)
imp = pd.Series(perm.importances_mean, index=X_test.columns).sort_values()
imp.sort_values(ascending=False).round(4).to_csv(
    f"{OUT}/05_feature_importance.csv", header=["importance"])
fig, ax = plt.subplots(figsize=(7, 4.5))
imp.plot.barh(ax=ax, color="#337ab7")
ax.set_title("Permutation Importance (penurunan F1-macro)")
plt.tight_layout()
plt.savefig(f"{OUT}/05_feature_importance.png", dpi=150)
plt.close()
log("\nFitur paling berpengaruh (permutation importance):")
log(imp.sort_values(ascending=False).round(4).head(5).to_string())

gap = res.iloc[2]["acc_train"] - res.iloc[2]["acc_test"]
log("\n--- Kesimpulan otomatis (periksa & sesuaikan di laporan) ---")
log(f"Selisih akurasi train-test model tuned: {gap:.3f} "
    f"({'indikasi overfitting' if gap > 0.1 else 'tidak ada overfitting berarti'}).")
if signif and acc_test - majority > 0.03:
    log(f"Model lebih baik dari baseline secara signifikan (+{acc_test - majority:.3f}). "
        "Cek apakah masih ada kebocoran/duplikat yang tersisa sebelum mengklaim ini.")
else:
    log("Model TIDAK lebih baik dari baseline secara bermakna. Ini hasil yang valid: "
        "dataset bersifat sintetis dan fitur tidak membawa sinyal tentang kondisi medis. "
        "Laporkan apa adanya sebagai temuan, bukan kegagalan.")


# ======================================================================
# FASE 6 - DEPLOYMENT
# ======================================================================
header("FASE 6: DEPLOYMENT")
MODEL_PATH = f"{OUT}/model_final.joblib"
joblib.dump({"model": tuned, "classes": class_names}, MODEL_PATH, compress=3)
size_mb = os.path.getsize(MODEL_PATH) / 1e6
log(f"Model + preprocessing disimpan: {MODEL_PATH} ({size_mb:.1f} MB)")
if size_mb > 90:
    log("PERINGATAN: ukuran > 90 MB, terlalu besar untuk GitHub. "
        "Kecilkan n_estimators / max_depth atau naikkan min_samples_leaf.")

contoh = pd.DataFrame([{
    "age": 55, "billing_amount": 25000.0, "length_of_stay": 10,
    "admission_month": 6, "admission_dayofweek": 2, "admission_year": 2022,
    "billing_per_day": 2500.0, "gender": "Male", "blood_type": "O+",
    "insurance_provider": "Cigna", "admission_type": "Emergency",
    "test_results": "Normal"}])
proba = tuned.predict_proba(contoh)[0]
log("Contoh prediksi pasien baru:")
for c, p in sorted(zip(class_names, proba), key=lambda t: -t[1]):
    log(f"   {c:<14} {p:.3f}")
log("""
Rekomendasi deployment:
 - JANGAN dipakai untuk keputusan klinis nyata (data sintetis, performa mendekati acak).
 - Jika performa ~acak, rekomendasi utamanya: kumpulkan fitur klinis nyata
   (tekanan darah, gula darah, BMI, gejala, riwayat penyakit) lalu ulangi CRISP-DM.
 - Pantau drift dan lakukan retraining berkala bila model dipakai.""")

with open(f"{OUT}/ringkasan.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(log_lines))
print(f"\nSELESAI. Semua hasil ada di folder '{OUT}/'")
