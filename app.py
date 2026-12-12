import os
import numpy as np
import cv2
import streamlit as st
from PIL import Image
from catboost import CatBoostClassifier
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

KELAS = ['grade_a', 'grade_b', 'grade_c', 'reject']

# Basis aturan. CF pakar masih contoh, ganti dengan hasil wawancara pengepul.
ATURAN = [
    ('R1',  ['kelas=grade_a'], 'mutu=tinggi', 0.9),
    ('R2',  ['kelas=grade_b'], 'mutu=sedang', 0.8),
    ('R3',  ['kelas=grade_c'], 'mutu=rendah', 0.8),
    ('R4',  ['kelas=reject'],  'mutu=tidak_layak', 0.9),
    ('R5',  ['mutu=tinggi'],   'harga=rentang_atas', 0.8),
    ('R6',  ['mutu=sedang'],   'harga=rentang_tengah', 0.8),
    ('R7',  ['mutu=rendah'],   'harga=rentang_bawah', 0.7),
    ('R8',  ['mutu=tidak_layak'], 'saran=pisahkan, jangan dijual sebagai konsumsi', 0.9),
    ('R9',  ['mutu=tinggi'],   'saran=periksa kadar air sebelum transaksi', 0.7),
    ('R10', ['keyakinan=rendah'], 'saran=periksa manual oleh pengepul', 0.9),
]

# Isi dari pengepul atau dinas, lengkap dengan tanggal dan sumber.
HARGA = {
    'rentang_atas': 'Rp19.000 - Rp22.000 per kg (batas bawah saat hujan)',
    'rentang_tengah': 'Rp12.000 - Rp15.000 per kg (batas bawah saat hujan)',
    'rentang_bawah': 'Rp7.000 - Rp10.000 per kg (batas bawah saat hujan)',
}
SUMBER_HARGA = ('Estimasi dari pengepul di Muna, TANGGAL 9 Desember 2026. '
                'Berlaku sekitar 1-2 hari, setelah itu dapat berubah.')

def fitur(img_bgr):
    img = cv2.resize(img_bgr, (256, 256))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    f = []
    for c, rng in zip(range(3), [180, 256, 256]):
        h = cv2.calcHist([hsv], [c], None, [16], [0, rng]).flatten()
        f += list(h / h.sum())
        f += [hsv[:, :, c].mean(), hsv[:, :, c].std()]
    for c in range(3):
        f += [img[:, :, c].mean(), img[:, :, c].std()]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = (gray // 8).astype('uint8')
    glcm = graycomatrix(g, [1, 3], [0, np.pi / 2], levels=32,
                        symmetric=True, normed=True)
    for p in ['contrast', 'homogeneity', 'energy', 'correlation', 'dissimilarity']:
        f.append(graycoprops(glcm, p).mean())
    lbp = local_binary_pattern(gray, 8, 1, 'uniform')
    hl, _ = np.histogram(lbp, bins=10, range=(0, 10))
    f += list(hl / hl.sum())
    return f


def inferensi(proba, ambang=0.7):
    fakta = {}
    for i, k in enumerate(KELAS):
        if proba[i] >= 0.05:
            fakta[f'kelas={k}'] = float(proba[i])
    if proba.max() < ambang:
        fakta['keyakinan=rendah'] = 1.0
    jejak, ditembak, berubah = [], set(), True
    while berubah:
        berubah = False
        for rid, jika, maka, cfp in ATURAN:
            if rid in ditembak or not all(j in fakta for j in jika):
                continue
            cf = min(fakta[j] for j in jika) * cfp
            if maka in fakta:
                cf = fakta[maka] + cf * (1 - fakta[maka])
            fakta[maka] = cf
            ditembak.add(rid)
            jejak.append((rid, ' DAN '.join(jika), maka, round(cf, 3)))
            berubah = True
    return fakta, jejak


@st.cache_resource
def muat_model():
    m = CatBoostClassifier()
    m.load_model(os.path.join(os.path.dirname(__file__), 'catboost_mete.cbm'))
    return m


st.set_page_config(page_title='Mutu Gelondong Mete Muna')
st.title('Penentuan Mutu Visual Gelondong Jambu Mete')
st.caption('Kabupaten Muna | CatBoost + aturan IF-THEN, forward chaining, '
           'dan certainty factor')

file = st.file_uploader('Unggah foto satu gelondong (dari atas, latar polos)',
                        type=['jpg', 'jpeg', 'png'])

if file:
    img = Image.open(file).convert('RGB')
    st.image(img, width=300)
    bgr = np.ascontiguousarray(np.array(img)[:, :, ::-1])
    proba = muat_model().predict_proba(np.array([fitur(bgr)]))[0]

    st.subheader('1. Hasil model (CatBoost)')
    st.bar_chart({k: float(p) for k, p in zip(KELAS, proba)})
    st.write(f'Kelas terprediksi: **{KELAS[int(proba.argmax())]}** '
             f'(peluang {proba.max():.2f})')

    fakta, jejak = inferensi(proba)

    st.subheader('2. Kesimpulan aturan')
    for k, v in fakta.items():
        if k.startswith('kelas=') or k.startswith('keyakinan='):
            continue
        nama, nilai = k.split('=', 1)
        if nama == 'harga':
            nilai = HARGA.get(nilai, nilai)
        st.write(f'- **{nama}**: {nilai} (CF {v:.3f})')

    st.subheader('3. Jejak aturan (forward chaining)')
    st.table([{'Aturan': a, 'Jika': b, 'Maka': c, 'CF': d}
              for a, b, c, d in jejak])

    st.warning('Hanya menilai ciri visual. Kadar air dan rendemen tidak '
               'terlihat di foto. Harga berupa estimasi, bukan keputusan '
               'transaksi.')
    st.caption(SUMBER_HARGA)


    proba = muat_model().predict_proba(np.array([fitur(bgr)]))[0]
       if proba.max() < 0.7:
              st.error('Peluang tertinggi di bawah 0,7. Foto mungkin bukan gelondong '
                 'atau tidak sesuai panduan (satu gelondong, dari atas, latar '
                 'polos). Hasil di bawah tidak dapat diandalkan; periksa manual.')
