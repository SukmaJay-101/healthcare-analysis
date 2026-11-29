"""
Aplikasi Streamlit - Laporan CRISP-DM: Klasifikasi Medical Condition
Jalankan lokal :  streamlit run app.py
Prasyarat      :  folder output_healthcare/ (hasil dari crisp_dm_healthcare.py)
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

OUT = Path(__file__).parent / "output_healthcare"

st.set_page_config(page_title="CRISP-DM Healthcare", page_icon="🏥", layout="wide")


# ---------- helper ----------
def show_img(name, caption=None):
    p = OUT / name
    if p.exists():
        st.image(str(p), caption=caption, use_container_width=True)
    else:
        st.warning(f"File tidak ditemukan: {name}")


def show_csv(name, caption=None):
    p = OUT / name
    if p.exists():
        if caption:
            st.caption(caption)
        st.dataframe(pd.read_csv(p), use_container_width=True, hide_index=True)
    else:
        st.warning(f"File tidak ditemukan: {name}")


@st.cache_resource
def load_model():
    bundle = joblib.load(OUT / "model_final.joblib")
    return bundle["model"], bundle["classes"]


# ---------- halaman ----------
def page_ringkasan():
    st.title("🏥 Klasifikasi Medical Condition dengan CRISP-DM")
    st.write(
        "Proyek ini menerapkan kerangka **CRISP-DM** pada Healthcare Dataset "
        "(Kaggle, data sintetis) untuk memprediksi 6 kondisi medis: Arthritis, "
        "Asthma, Cancer, Diabetes, Hypertension, dan Obesity."
    )
    show_csv("05_evaluasi.csv", "Ringkasan performa pada data uji")
    st.info(
        "Bandingkan akurasi model dengan baseline (tebakan acak ≈ 16,7%). "
        "Jika selisihnya tidak signifikan, itu temuan penting: fitur pada dataset "
        "ini tidak membawa sinyal tentang kondisi medis."
    )
    txt = OUT / "ringkasan.txt"
    if txt.exists():
        with st.expander("Log lengkap eksekusi (ringkasan.txt)"):
            st.code(txt.read_text(encoding="utf-8"))


def page_business():
    st.header("1. Business Understanding")
    st.markdown(
        """
- **Tujuan bisnis**: membantu perencanaan sumber daya rumah sakit.
- **Tujuan data mining**: klasifikasi multikelas `Medical Condition`.
- **Kriteria sukses**: akurasi dan F1-macro signifikan di atas baseline.
- **Metode**: Logistic Regression, KNN, Random Forest, Hist. Gradient Boosting.
"""
    )


def page_data_understanding():
    st.header("2. Data Understanding")
    c1, c2 = st.columns(2)
    with c1:
        show_img("02_distribusi_target.png", "Distribusi target")
    with c2:
        show_img("02_korelasi.png", "Korelasi fitur numerik")
    show_img("02_eksplorasi.png", "Eksplorasi fitur")
    show_csv("02_uji_asosiasi.csv", "Uji asosiasi fitur vs target (p < 0.05 = ada hubungan)")
    show_csv("02_statistik_deskriptif.csv", "Statistik deskriptif")


def page_preparation():
    st.header("3. Data Preparation")
    st.markdown(
        """
- Standarisasi teks (nama) lalu **hapus duplikat** (termasuk duplikat tersembunyi)
- Nilai tidak valid (billing ≤ 0) → kosong → **imputasi**
- **Feature engineering**: length of stay, bulan/hari/tahun masuk, billing per hari
- Buang kolom identitas dan potensi *leakage* (`medication`)
- **Split sebelum** imputasi/scaling · **Winsorizing** outlier · **One-Hot** · **StandardScaler**
"""
    )
    show_img("03_scaling_before_after.png", "Sebelum vs sesudah scaling")
    show_csv("03_missing_before_after.csv", "Missing value sebelum vs sesudah imputasi")


def page_modeling():
    st.header("4. Modeling")
    show_img("04_perbandingan_model_scaling.png", "Perbandingan model: tanpa vs dengan scaling")
    show_csv("04_perbandingan_model_scaling.csv")
    show_csv("04_hasil_tuning_top10.csv", "10 kombinasi hyperparameter terbaik (GridSearchCV)")


def page_evaluation():
    st.header("5. Evaluation")
    show_csv("05_evaluasi.csv", "Baseline vs model sebelum/sesudah tuning")
    show_csv("05_uji_signifikansi.csv", "Uji binomial: accuracy vs baseline mayoritas")
    c1, c2 = st.columns(2)
    with c1:
        show_img("05_confusion_matrix.png", "Confusion matrix")
    with c2:
        show_img("05_feature_importance.png", "Permutation importance")
    show_img("05_perbandingan_baseline.png", "Perbandingan dengan baseline")


def page_deployment():
    st.header("6. Deployment: Coba Prediksi")
    st.warning(
        "Demo edukasi. Model dilatih pada data **sintetis** dengan performa mendekati "
        "tebakan acak. **Jangan dipakai untuk keputusan klinis.**"
    )
    try:
        model, classes = load_model()
    except Exception as e:
        st.error(f"Model tidak bisa dimuat: {e}")
        return

    with st.form("form_prediksi"):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Umur", 1, 120, 50)
        gender = c1.selectbox("Gender", ["Male", "Female"])
        blood = c1.selectbox("Golongan darah",
                             ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"])
        insurance = c2.selectbox("Asuransi", ["Aetna", "Blue Cross", "Cigna",
                                              "Medicare", "UnitedHealthcare"])
        adm_type = c2.selectbox("Tipe masuk", ["Elective", "Emergency", "Urgent"])
        test = c2.selectbox("Hasil tes", ["Normal", "Abnormal", "Inconclusive"])
        billing = c3.number_input("Biaya (billing)", 0.0, 200000.0, 25000.0, step=500.0)
        d_in = c3.date_input("Tanggal masuk", pd.Timestamp("2022-06-01"))
        d_out = c3.date_input("Tanggal keluar", pd.Timestamp("2022-06-10"))
        submit = st.form_submit_button("Prediksi")

    if submit:
        los = (pd.Timestamp(d_out) - pd.Timestamp(d_in)).days
        if los < 0:
            st.error("Tanggal keluar tidak boleh sebelum tanggal masuk.")
            return
        row = pd.DataFrame([{
            "age": age, "billing_amount": billing, "length_of_stay": los,
            "admission_month": d_in.month, "admission_dayofweek": d_in.weekday(),
            "admission_year": d_in.year, "billing_per_day": billing / max(los, 1),
            "gender": gender, "blood_type": blood, "insurance_provider": insurance,
            "admission_type": adm_type, "test_results": test,
        }])
        proba = model.predict_proba(row)[0]
        res = (pd.DataFrame({"Kondisi": classes, "Probabilitas": proba})
               .sort_values("Probabilitas", ascending=False))
        st.subheader(f"Prediksi: {res.iloc[0]['Kondisi']}")
        st.bar_chart(res.set_index("Kondisi"))
        st.caption("Probabilitas yang hampir merata (≈ 0,17 per kelas) menandakan "
                   "model tidak yakin: sesuai temuan di fase evaluasi.")


PAGES = {
    "Ringkasan": page_ringkasan,
    "1. Business Understanding": page_business,
    "2. Data Understanding": page_data_understanding,
    "3. Data Preparation": page_preparation,
    "4. Modeling": page_modeling,
    "5. Evaluation": page_evaluation,
    "6. Deployment": page_deployment,
}

st.sidebar.title("CRISP-DM")
choice = st.sidebar.radio("Navigasi", list(PAGES))
st.sidebar.caption("Dataset: Kaggle · prasad22/healthcare-dataset")

if not OUT.exists():
    st.error("Folder output_healthcare/ tidak ditemukan. Jalankan crisp_dm_healthcare.py dulu.")
else:
    PAGES[choice]()
