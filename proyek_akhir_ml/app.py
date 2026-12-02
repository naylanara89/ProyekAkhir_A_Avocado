"""Aplikasi web prediksi kategori alpukat.

Aplikasi ini TIDAK melatih model. Aplikasi hanya memuat Pipeline hasil
notebook (model_terpilih.joblib) dan memanggil predict().

Menjalankan di komputer sendiri: streamlit run app.py
"""

import json

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title='AvocadoClass', layout='centered')


@st.cache_resource
def muat_artefak():
    """Memuat model dan metadata satu kali selama aplikasi berjalan."""
    model = joblib.load('model_terpilih.joblib')

    with open('metadata.json', encoding='utf-8') as f:
        meta = json.load(f)

    return model, meta


model, meta = muat_artefak()

# --------------------------------------------------------- judul aplikasi
st.title('AvocadoClass')
st.caption('Prediksi Kategori Alpukat dengan Machine Learning.')

with st.expander('Tentang aplikasi ini'):
    st.write(
        'Aplikasi ini menggunakan model Machine Learning untuk '
        'memprediksi kategori alpukat berdasarkan data penjualan. '
        'Kategori yang diprediksi terdiri dari Conventional dan Organic.'
    )

    if 'metrik_uji' in meta:
        st.write('Kinerja model pada data uji:', meta['metrik_uji'])

    st.warning(
        'Hasil prediksi merupakan perkiraan berdasarkan pola data '
        'yang dipelajari model, bukan jaminan kategori sebenarnya.'
    )


# -------------------------------------------------------------- formulir
st.sidebar.header('Masukkan Data Penjualan Alpukat')

isian = {}

for kolom in meta['fitur_numerik']:
    bawah, atas = meta['rentang_numerik'][kolom]

    bulat = float(bawah).is_integer() and float(atas).is_integer()

    if bulat:
        isian[kolom] = st.sidebar.number_input(
            kolom,
            min_value=int(bawah),
            max_value=int(atas),
            value=int((bawah + atas) // 2),
            step=1,
        )
    else:
        isian[kolom] = st.sidebar.number_input(
            kolom,
            min_value=float(bawah),
            max_value=float(atas),
            value=float((bawah + atas) / 2),
            step=0.01,
            format='%.3f',
        )


for kolom in meta['fitur_kategorik']:
    isian[kolom] = st.sidebar.selectbox(
        kolom,
        meta['nilai_kategorik'][kolom]
    )


# Menyusun urutan kolom agar sama dengan saat model dilatih.
baris = pd.DataFrame([isian])[meta['kolom_input']]


# ------------------------------------------------------- data prediksi
st.subheader('Data yang Akan Diprediksi')
st.dataframe(baris, use_container_width=True)


# -------------------------------------------------------------- prediksi
if st.button('Prediksi', type='primary'):

    hasil = model.predict(baris)[0]

    if str(hasil).lower() == 'conventional':
        st.success(
            'Hasil prediksi: **Conventional**'
        )

    elif str(hasil).lower() == 'organic':
        st.success(
            'Hasil prediksi: **Organic**'
        )

    else:
        st.info(f'Hasil prediksi: **{hasil}**')

    if hasattr(model, 'predict_proba'):
        peluang = model.predict_proba(baris)[0]

        tabel = pd.DataFrame(
            {
                'Kelas': model.classes_.astype(str),
                'Peluang': peluang.round(4)
            }
        ).set_index('Kelas')

        st.subheader('Peluang Tiap Kelas')
        st.bar_chart(tabel)

        st.caption(
            'Peluang menunjukkan hasil perhitungan model terhadap '
            'masing-masing kelas, bukan kepastian hasil prediksi.'
        )


# --------------------------------------------------- prediksi banyak data
st.divider()

st.subheader('Prediksi Banyak Data Sekaligus')

st.write(
    'Unggah file lima_baris_uji.csv untuk memeriksa kesesuaian '
    'hasil prediksi aplikasi dengan hasil prediksi dari notebook.'
)

berkas = st.file_uploader('Unggah Berkas CSV', type='csv')

if berkas is not None:

    data = pd.read_csv(berkas)

    kurang = [
        k for k in meta['kolom_input']
        if k not in data.columns
    ]

    if kurang:
        st.error(f'Kolom berikut tidak ditemukan: {kurang}')

    else:
        siap = data[meta['kolom_input']]

        data['y_prediksi_aplikasi'] = model.predict(siap)

        st.dataframe(data, use_container_width=True)

        if 'y_prediksi_colab' in data.columns:

            cocok = (
                data['y_prediksi_colab']
                == data['y_prediksi_aplikasi']
            ).all()

            if cocok:
                st.success(
                    'Seluruh prediksi aplikasi sama dengan prediksi Colab.'
                )

            else:
                st.error(
                    'Terdapat hasil prediksi yang berbeda. '
                    'Periksa urutan kolom dan berkas model yang digunakan.'
                )
