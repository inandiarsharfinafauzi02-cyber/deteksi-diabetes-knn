import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="Deteksi Dini Risiko Diabetes",
    page_icon="🩺",
    layout="centered"
)

# Memuat model KNN
@st.cache_resource
def muat_model():
    return joblib.load("model_diabetes_knn.pkl")

model = muat_model()

# Judul aplikasi
st.title("🩺 Deteksi Dini Risiko Diabetes")
st.write(
    "Aplikasi klasifikasi risiko diabetes menggunakan "
    "metode K-Nearest Neighbor (KNN)."
)

with st.expander("Tentang model dan batasannya"):
    st.markdown(
        "- Model dilatih pada dataset **Pima Indians Diabetes** "
        "(768 data, perempuan berusia 21 tahun ke atas).\n"
        "- Model memakai **K = 13** dan **4 fitur terpenting**: "
        "Glucose, BMI, Pregnancies, dan Age.\n"
        "- Kolom lain (BloodPressure, SkinThickness, Insulin, "
        "DiabetesPedigreeFunction) tidak memengaruhi hasil.\n"
        "- Hasil evaluasi 10-Fold: accuracy 77,3%, precision 70,2%, "
        "recall 63,1%, ROC-AUC 82,9%.\n"
        "- Recall 63,1% berarti sebagian kasus diabetes "
        "dapat tidak terdeteksi."
    )

st.divider()

# Form input
st.subheader("1. Input Data Kesehatan")
st.caption(
    "Isi **0** pada kolom yang nilainya tidak diketahui "
    "(Glucose, BloodPressure, SkinThickness, Insulin, BMI); "
    "nilai 0 akan diganti dengan median data latih."
)

with st.form("form_prediksi"):

    pregnancies = st.number_input(
        "Pregnancies (Jumlah Kehamilan)",
        min_value=0, max_value=20, value=1
    )

    glucose = st.number_input(
        "Glucose (Kadar Glukosa)",
        min_value=0.0, value=120.0
    )

    blood_pressure = st.number_input(
        "BloodPressure (Tekanan Darah)",
        min_value=0.0, value=72.0
    )

    skin_thickness = st.number_input(
        "SkinThickness (Ketebalan Kulit)",
        min_value=0.0, value=29.0
    )

    insulin = st.number_input(
        "Insulin (Kadar Insulin)",
        min_value=0.0, value=125.0
    )

    bmi = st.number_input(
        "BMI (Indeks Massa Tubuh)",
        min_value=0.0, value=32.0
    )

    dpf = st.number_input(
        "DiabetesPedigreeFunction",
        min_value=0.0, value=0.47, step=0.01
    )

    age = st.number_input(
        "Age (Usia, minimal 21 tahun)",
        min_value=21, max_value=100, value=33
    )

    tombol = st.form_submit_button(
        "Prediksi Risiko",
        use_container_width=True
    )

# Proses prediksi
if tombol:

    data_baru = pd.DataFrame([{
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age
    }])

    kolom_nol = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI"
    ]

    data_baru[kolom_nol] = data_baru[kolom_nol].replace(
        0, np.nan
    )

    hasil = int(model.predict(data_baru)[0])
    probabilitas = model.predict_proba(data_baru)[0][1]
    tetangga_positif = round(probabilitas * 13)

    st.divider()
    st.subheader("2. Hasil Prediksi")

    if hasil == 1:
        st.warning("Terindikasi Risiko Diabetes")
    else:
        st.success("Cenderung Tidak Terindikasi Diabetes")

    st.write(
        f"Dari 13 data terdekat, **{tetangga_positif}** berkelas diabetes "
        f"(**{probabilitas:.1%}**)."
    )

    if 0.4 <= probabilitas <= 0.6:
        st.info(
            "Hasil berada dekat batas 50%, sehingga kurang pasti. "
            "Sebaiknya lakukan pemeriksaan lebih lanjut."
        )

    st.caption(
        "Hasil ini merupakan prediksi model, bukan diagnosis medis."
    )

st.divider()
