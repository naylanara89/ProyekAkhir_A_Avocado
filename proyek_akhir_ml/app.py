# =========================================================
# EKSPERIMEN FITUR RINGKAS AVOCADOCLASS
# =========================================================

import os
import json
import joblib
import shutil
import sklearn
import numpy as np
import pandas as pd

from datetime import date
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, f1_score

# Pastikan versi sesuai proyek
assert (
    sklearn.__version__ == "1.9.1"
), "Gunakan scikit-learn 1.9.1 seperti notebook sebelumnya."


# ---------------------------------------------------------
# 1. MENGGABUNGKAN FITUR VOLUME
# ---------------------------------------------------------


def buat_fitur_ringkas(data):

    hasil = pd.DataFrame(index=data.index)

    hasil["AveragePrice"] = data["AveragePrice"]

    # Gabungan penjualan alpukat berdasarkan kode PLU
    hasil["Total PLU"] = data[["4046", "4225", "4770"]].sum(axis=1)

    # Gabungan penjualan seluruh ukuran kemasan
    hasil["Total Bags"] = data[["Small Bags", "Large Bags", "XLarge Bags"]].sum(axis=1)

    hasil["region"] = data["region"]

    return hasil


X_train_ringkas = buat_fitur_ringkas(X_train)
X_test_ringkas = buat_fitur_ringkas(X_test)

fitur_numerik_baru = ["AveragePrice", "Total PLU", "Total Bags"]

fitur_kategorik_baru = ["region"]

print("Fitur sebelum penyederhanaan:", X_train.shape[1])
print("Fitur setelah penyederhanaan:", X_train_ringkas.shape[1])

display(X_train_ringkas.head())


# ---------------------------------------------------------
# 2. FUNGSI MEMBUAT PIPELINE
# ---------------------------------------------------------


def buat_alur_baru(model, pakai_skala=True):

    langkah_numerik = [("imputasi", SimpleImputer(strategy="median"))]

    if pakai_skala:
        langkah_numerik.append(("skala", StandardScaler()))

    alur_kategorik = Pipeline(
        [
            ("imputasi", SimpleImputer(strategy="most_frequent")),
            ("encoding", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        [
            ("num", Pipeline(langkah_numerik), fitur_numerik_baru),
            ("kat", alur_kategorik, fitur_kategorik_baru),
        ]
    )

    return Pipeline([("prep", preprocessor), ("model", model)])


# ---------------------------------------------------------
# 3. MEMBANDINGKAN TIGA VARIAN
# ---------------------------------------------------------

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

daftar_model = {
    "Varian 1 - kNN dasar": (
        KNeighborsClassifier(n_neighbors=5, weights="uniform", metric="euclidean"),
        True,
    ),
    "Varian 2 - kNN tuning": (
        KNeighborsClassifier(n_neighbors=1, weights="uniform", metric="manhattan"),
        True,
    ),
    "Varian 3 - Naive Bayes": (GaussianNB(var_smoothing=1e-15), False),
}

hasil_eksperimen = []
alur_model = {}

for nama, (algoritma, skala) in daftar_model.items():

    alur = buat_alur_baru(algoritma, pakai_skala=skala)

    skor = cross_val_score(alur, X_train_ringkas, y_train, cv=cv, scoring="f1_macro")

    alur.fit(X_train_ringkas, y_train)

    prediksi_uji = alur.predict(X_test_ringkas)

    hasil_eksperimen.append(
        {
            "Varian": nama,
            "Macro-F1 CV": round(float(skor.mean()), 4),
            "Simpangan Baku": round(float(skor.std()), 4),
            "Macro-F1 Uji": round(
                float(f1_score(y_test, prediksi_uji, average="macro")), 4
            ),
            "Accuracy Uji": round(float(accuracy_score(y_test, prediksi_uji)), 4),
        }
    )

    alur_model[nama] = alur


tabel_eksperimen = pd.DataFrame(hasil_eksperimen)

print("HASIL EKSPERIMEN FITUR RINGKAS")
display(tabel_eksperimen)


# ---------------------------------------------------------
# 4. MEMASTIKAN VARIAN 2 TETAP MENJADI PILIHAN
# ---------------------------------------------------------

nama_terpilih = "Varian 2 - kNN tuning"

skor_terpilih = tabel_eksperimen.loc[
    tabel_eksperimen["Varian"] == nama_terpilih, "Macro-F1 CV"
].iloc[0]

skor_terbaik = tabel_eksperimen["Macro-F1 CV"].max()

if skor_terpilih < skor_terbaik:

    raise ValueError(
        "Varian 2 bukan model dengan Macro-F1 CV tertinggi. "
        "Periksa kembali hasil eksperimen sebelum menentukan model aplikasi."
    )

model_terpilih = alur_model[nama_terpilih]

NAMA_MODEL = "Varian 2 - kNN tuning (4 fitur ringkas)"

print("Model terpilih:", NAMA_MODEL)


# ---------------------------------------------------------
# 5. EVALUASI MODEL TERPILIH
# ---------------------------------------------------------

y_pred = model_terpilih.predict(X_test_ringkas)

metrik_uji = {
    "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
    "macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 4),
}

print("Metrik pengujian:")
print(metrik_uji)


# ---------------------------------------------------------
# 6. MEMBUAT METADATA BARU
# ---------------------------------------------------------

metadata = {
    "nama_model": NAMA_MODEL,
    "tanggal_dibuat": str(date.today()),
    "versi_sklearn": sklearn.__version__,
    "kolom_input": list(X_train_ringkas.columns),
    "fitur_numerik": fitur_numerik_baru,
    "fitur_kategorik": fitur_kategorik_baru,
    "nilai_kategorik": {
        "region": sorted(X_train_ringkas["region"].dropna().unique().tolist())
    },
    "rentang_numerik": {
        kolom: [
            float(X_train_ringkas[kolom].min()),
            float(X_train_ringkas[kolom].max()),
        ]
        for kolom in fitur_numerik_baru
    },
    "nilai_awal_numerik": {
        kolom: float(X_train_ringkas[kolom].median()) for kolom in fitur_numerik_baru
    },
    "nilai_awal_kategorik": {"region": str(X_train_ringkas["region"].mode().iloc[0])},
    "kelas": sorted(str(k) for k in y_train.unique()),
    "metrik_uji": metrik_uji,
}


# ---------------------------------------------------------
# 7. MENYIMPAN MODEL DAN METADATA
# ---------------------------------------------------------

joblib.dump(model_terpilih, "model_terpilih.joblib")

with open("metadata.json", "w", encoding="utf-8") as f:

    json.dump(metadata, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------
# 8. MEMBUAT LIMA BARIS DATA UJI
# ---------------------------------------------------------

lima = X_test_ringkas.head(5).copy()

lima["y_aktual"] = y_test.head(5).values

lima["y_prediksi_colab"] = model_terpilih.predict(X_test_ringkas.head(5))

lima.to_csv("lima_baris_uji.csv", index=False)


# ---------------------------------------------------------
# 9. MEMERIKSA MODEL HASIL PENYIMPANAN
# ---------------------------------------------------------

model_muat = joblib.load("model_terpilih.joblib")

contoh = X_test_ringkas.iloc[[0]]

prediksi_awal = model_terpilih.predict(contoh)
prediksi_muat = model_muat.predict(contoh)

cocok = bool(np.array_equal(prediksi_awal, prediksi_muat))

print("Cocok:", cocok)

assert cocok, "Model hasil penyimpanan tidak sesuai!"


# ---------------------------------------------------------
# 10. MENYALIN ARTEFAK KE GOOGLE DRIVE
# ---------------------------------------------------------

FOLDER = "/content/drive/MyDrive/proyek_akhir_ml"

os.makedirs(FOLDER, exist_ok=True)

for nama in ["model_terpilih.joblib", "metadata.json", "lima_baris_uji.csv"]:

    shutil.copy2(nama, os.path.join(FOLDER, nama))

    print("Berhasil disimpan:", nama)


print("\nSeluruh artefak berhasil diperbarui.")
