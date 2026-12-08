"""
Aplikasi web prediksi kategori alpukat.

Aplikasi tidak melatih model ulang.
Aplikasi hanya memuat Pipeline hasil eksperimen
dan menggunakannya untuk melakukan prediksi.

Menjalankan aplikasi:
streamlit run app.py
"""

import json
import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

# =========================================================
# KONFIGURASI APLIKASI
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="AvocadoClass", page_icon="🥑", layout="wide")


# =========================================================
# MEMUAT MODEL DAN METADATA
# =========================================================


@st.cache_resource
def muat_artefak():
    model = joblib.load(BASE_DIR / "model_terpilih.joblib")

    with open(BASE_DIR / "metadata.json", encoding="utf-8") as f:
        meta = json.load(f)

    return model, meta


model, meta = muat_artefak()


# =========================================================
# INFORMASI FITUR
# =========================================================

nama_fitur = {
    "AveragePrice": "Harga Rata-rata Alpukat (USD)",
    "4046": "Penjualan Alpukat PLU 4046",
    "4225": "Penjualan Alpukat PLU 4225",
    "4770": "Penjualan Alpukat PLU 4770",
    "Small Bags": "Penjualan Kemasan Kecil",
    "Large Bags": "Penjualan Kemasan Besar",
    "XLarge Bags": "Penjualan Kemasan Ekstra Besar",
    "year": "Tahun Penjualan",
    "bulan": "Bulan Penjualan",
    "region": "Wilayah Penjualan",
}

bantuan_fitur = {
    "AveragePrice": "Masukkan harga rata-rata alpukat dalam USD.",
    "4046": "Jumlah penjualan alpukat dengan kode PLU 4046.",
    "4225": "Jumlah penjualan alpukat dengan kode PLU 4225.",
    "4770": "Jumlah penjualan alpukat dengan kode PLU 4770.",
    "Small Bags": "Jumlah penjualan alpukat dalam kemasan kecil.",
    "Large Bags": "Jumlah penjualan alpukat dalam kemasan besar.",
    "XLarge Bags": "Jumlah penjualan alpukat dalam kemasan ekstra besar.",
    "year": "Tahun terjadinya penjualan.",
    "bulan": "Bulan terjadinya penjualan, dari 1 sampai 12.",
    "region": "Pilih wilayah tempat penjualan berlangsung.",
}


# =========================================================
# JUDUL DAN PENJELASAN
# =========================================================

st.title("🥑 AvocadoClass")

st.subheader("Prediksi Kategori Alpukat dengan Machine Learning")

st.write(
    "AvocadoClass membantu memprediksi kategori alpukat "
    "berdasarkan informasi harga dan data penjualan."
)

with st.expander("Tentang AvocadoClass"):

    st.write(
        "Aplikasi ini menggunakan model Machine Learning "
        "untuk memprediksi dua kategori alpukat, yaitu "
        "Conventional dan Organic."
    )

    st.info(
        "Masukkan data penjualan sesuai informasi yang tersedia. "
        "Hasil prediksi merupakan perkiraan berdasarkan pola "
        "yang dipelajari model, bukan jaminan kategori sebenarnya."
    )

    if "metrik_uji" in meta:
        st.write("Kinerja model pada data uji:")
        st.json(meta["metrik_uji"])


# =========================================================
# FUNGSI INPUT NUMERIK
# =========================================================


def buat_input_numerik(kolom):

    bawah, atas = meta["rentang_numerik"][kolom]

    bawah = float(bawah)
    atas = float(atas)

    nilai_awal = (bawah + atas) / 2

    label = nama_fitur.get(kolom, kolom)

    bantuan = bantuan_fitur.get(kolom, "Masukkan nilai sesuai data penjualan.")

    bulat = bawah.is_integer() and atas.is_integer()

    if bulat:

        return st.number_input(
            label,
            min_value=int(bawah),
            max_value=int(atas),
            value=int(nilai_awal),
            step=1,
            help=bantuan,
            key=f"input_{kolom}",
        )

    return st.number_input(
        label,
        min_value=bawah,
        max_value=atas,
        value=nilai_awal,
        step=0.01,
        format="%.2f",
        help=bantuan,
        key=f"input_{kolom}",
    )


# =========================================================
# PREDIKSI SATU DATA
# =========================================================

st.divider()

st.header("1. Prediksi Satu Data")

st.write(
    "Isi informasi penjualan berikut untuk mendapatkan " "prediksi kategori alpukat."
)

isian = {}

with st.form("form_prediksi"):

    # -----------------------------------------------------
    # INFORMASI HARGA DAN WAKTU
    # -----------------------------------------------------

    st.subheader("Informasi Harga dan Waktu")

    kolom1, kolom2 = st.columns(2)

    with kolom1:

        if "AveragePrice" in meta["fitur_numerik"]:

            isian["AveragePrice"] = buat_input_numerik("AveragePrice")

        if "year" in meta["fitur_numerik"]:

            isian["year"] = buat_input_numerik("year")

    with kolom2:

        if "bulan" in meta["fitur_numerik"]:

            isian["bulan"] = buat_input_numerik("bulan")

    st.divider()

    # -----------------------------------------------------
    # VOLUME PENJUALAN PLU
    # -----------------------------------------------------

    st.subheader("Volume Penjualan Berdasarkan Kode PLU")

    st.caption(
        "PLU merupakan kode identifikasi produk "
        "yang digunakan dalam pencatatan penjualan alpukat."
    )

    kolom1, kolom2, kolom3 = st.columns(3)

    fitur_plu = ["4046", "4225", "4770"]

    for kolom, tempat in zip(fitur_plu, [kolom1, kolom2, kolom3]):

        if kolom in meta["fitur_numerik"]:

            with tempat:

                isian[kolom] = buat_input_numerik(kolom)

    st.divider()

    # -----------------------------------------------------
    # VOLUME PENJUALAN KEMASAN
    # -----------------------------------------------------

    st.subheader("Volume Penjualan Berdasarkan Kemasan")

    kolom1, kolom2, kolom3 = st.columns(3)

    fitur_kemasan = ["Small Bags", "Large Bags", "XLarge Bags"]

    for kolom, tempat in zip(fitur_kemasan, [kolom1, kolom2, kolom3]):

        if kolom in meta["fitur_numerik"]:

            with tempat:

                isian[kolom] = buat_input_numerik(kolom)

    st.divider()

    # -----------------------------------------------------
    # WILAYAH PENJUALAN
    # -----------------------------------------------------

    st.subheader("Wilayah Penjualan")

    for kolom in meta["fitur_kategorik"]:

        label = nama_fitur.get(kolom, kolom)

        isian[kolom] = st.selectbox(
            label,
            meta["nilai_kategorik"][kolom],
            help=bantuan_fitur.get(kolom, "Pilih kategori yang sesuai."),
        )

    st.divider()

    tombol_prediksi = st.form_submit_button(
        "🥑 Prediksi Kategori Alpukat", type="primary", use_container_width=True
    )


# =========================================================
# MENAMPILKAN HASIL PREDIKSI
# =========================================================

if tombol_prediksi:

    # Menjaga urutan fitur sesuai model
    baris = pd.DataFrame([isian])[meta["kolom_input"]]

    try:

        hasil = model.predict(baris)[0]

        st.divider()

        st.header("Hasil Prediksi")

        if str(hasil).lower() == "conventional":

            st.success("### Hasil: CONVENTIONAL")

        elif str(hasil).lower() == "organic":

            st.success("### Hasil: ORGANIC")

        else:

            st.info(f"### Hasil: {hasil}")

        st.caption("Prediksi dihasilkan berdasarkan data yang kamu masukkan.")

        # -------------------------------------------------
        # PELUANG PREDIKSI
        # -------------------------------------------------

        if hasattr(model, "predict_proba"):

            peluang = model.predict_proba(baris)[0]

            tabel = pd.DataFrame(
                {"Kategori": model.classes_.astype(str), "Peluang": peluang}
            )

            st.subheader("Peluang Prediksi")

            kolom1, kolom2 = st.columns(2)

            for tempat, (_, data_kelas) in zip([kolom1, kolom2], tabel.iterrows()):

                with tempat:

                    st.metric(
                        data_kelas["Kategori"], f"{data_kelas['Peluang'] * 100:.2f}%"
                    )

            st.bar_chart(tabel.set_index("Kategori")["Peluang"] * 100)

            st.caption(
                "Nilai peluang merupakan keluaran perhitungan model, "
                "bukan kepastian kategori sebenarnya."
            )

        # -------------------------------------------------
        # DATA INPUT
        # -------------------------------------------------

        with st.expander("Lihat Kembali Data yang Dimasukkan"):

            st.dataframe(baris, use_container_width=True)

    except Exception as e:

        st.error(f"Prediksi gagal dilakukan: {e}")


# =========================================================
# PREDIKSI BANYAK DATA
# =========================================================

st.divider()

st.header("2. Prediksi Banyak Data")

st.write(
    "Gunakan fitur ini jika kamu memiliki data penjualan "
    "alpukat dalam bentuk CSV. Aplikasi akan memprediksi "
    "kategori untuk setiap baris data."
)

berkas = st.file_uploader("Pilih File CSV", type=["csv"], key="upload_csv")


if berkas is not None:

    try:

        data = pd.read_csv(berkas)

        # -------------------------------------------------
        # MEMERIKSA KOLOM
        # -------------------------------------------------

        kurang = [kolom for kolom in meta["kolom_input"] if kolom not in data.columns]

        if kurang:

            st.error("File CSV belum memiliki semua kolom " "yang dibutuhkan.")

            st.write("Kolom yang belum ditemukan:", kurang)

        elif data.empty:

            st.warning("File CSV tidak memiliki data.")

        else:

            st.write("Pratinjau Data:")

            st.dataframe(data.head(), use_container_width=True)

            siap = data[meta["kolom_input"]].copy()

            # -------------------------------------------------
            # TOMBOL PREDIKSI
            # -------------------------------------------------

            if st.button("Prediksi Semua Data", type="primary"):

                hasil_banyak = model.predict(siap)

                hasil_akhir = data.copy()

                hasil_akhir["Hasil Prediksi"] = hasil_banyak

                st.success(f"Berhasil memprediksi " f"{len(hasil_akhir)} baris data.")

                st.subheader("Hasil Prediksi Data")

                st.dataframe(hasil_akhir, use_container_width=True)

                # ---------------------------------------------
                # MEMBANDINGKAN HASIL DARI COLAB
                # ---------------------------------------------

                if "y_prediksi_colab" in hasil_akhir.columns:

                    cocok = (
                        hasil_akhir["y_prediksi_colab"].astype(str)
                        == pd.Series(hasil_banyak).astype(str)
                    ).all()

                    if cocok:

                        st.success(
                            "Seluruh prediksi aplikasi sama "
                            "dengan prediksi dari Colab."
                        )

                    else:

                        st.warning(
                            "Ada hasil prediksi yang berbeda "
                            "dengan hasil dari Colab."
                        )

                # ---------------------------------------------
                # MENGUNDUH HASIL
                # ---------------------------------------------

                csv_hasil = hasil_akhir.to_csv(index=False).encode("utf-8-sig")

                st.download_button(
                    label="Unduh Hasil Prediksi CSV",
                    data=csv_hasil,
                    file_name="hasil_prediksi_avocado.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

    except Exception as e:

        st.error(f"File CSV gagal diproses: {e}")


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption("AvocadoClass | Prediksi Kategori Alpukat dengan Machine Learning")
