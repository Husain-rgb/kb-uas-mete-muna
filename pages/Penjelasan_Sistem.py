import streamlit as st

st.set_page_config(page_title='Penjelasan Sistem', layout='wide')
st.title('Basis Pengetahuan dan Arsitektur Sistem')
st.caption('Klasifikasi mutu visual gelondong jambu mete, Kabupaten Muna')

# ---------------------------------------------------------------- 1
st.header('1. Alur sistem')
langkah = [
    ('1. Foto', 'Satu gelondong, dari atas, latar polos'),
    ('2. Ekstraksi fitur', '75 fitur: warna (HSV, RGB) dan tekstur (GLCM, LBP)'),
    ('3. CatBoost', 'Menghitung peluang tiap kelas mutu'),
    ('4. Forward chaining + CF', 'Aturan IF-THEN menyimpulkan mutu, harga, saran'),
    ('5. Keluaran', 'Kelas, rentang harga estimasi, saran, dan nilai CF'),
]
for col, (a, b) in zip(st.columns(5), langkah):
    col.info(f'**{a}**\n\n{b}')
st.write('Keluaran model (kelas dan peluang) menjadi **fakta awal** bagi '
         'komponen aturan. Inilah cara komponen ML dan AI klasik bekerja bersama.')

# ---------------------------------------------------------------- 2
st.header('2. Perbandingan dua model machine learning')
st.write('Data: 400 foto (100 per kelas), dibagi 320 latih dan 80 uji '
         '(stratified, 80:20). Kedua model diuji pada 80 foto uji yang sama.')
st.table([
    {'Model': 'MobileNetV2 (transfer learning)', 'Masukan': 'Foto 224x224',
     'Akurasi': 0.938, 'F1 macro': 0.937, 'Salah prediksi': '5 dari 80'},
    {'Model': 'CatBoost', 'Masukan': '75 fitur hasil ekstraksi',
     'Akurasi': 0.988, 'F1 macro': 0.987, 'Salah prediksi': '1 dari 80'},
])
st.write('Validasi silang 5-fold pada data latih CatBoost: F1 macro rata-rata **0,975**. '
         'CatBoost memperoleh F1 lebih tinggi, sehingga dipakai sebagai sumber fakta '
         'bagi aturan. Selisih ini hanya sekitar 4 foto dari 80, jadi jangan dibaca '
         'sebagai keunggulan besar.')

# ---------------------------------------------------------------- 3
st.header('3. Cara kerja CatBoost')
st.write('CatBoost adalah *gradient boosting*: banyak pohon keputusan kecil dibangun '
         'bertahap, dan tiap pohon baru memperbaiki kesalahan gabungan pohon sebelumnya.')
st.latex(r'F_m(x) = F_{m-1}(x) + \eta \cdot h_m(x)')
st.write('Untuk empat kelas, skor tiap kelas diubah menjadi peluang dengan softmax:')
st.latex(r'P(k \mid x) = \frac{e^{F_k(x)}}{\sum_{j=1}^{4} e^{F_j(x)}}')
st.table([
    {'Parameter': 'iterations', 'Nilai': '500', 'Arti': 'Jumlah pohon'},
    {'Parameter': 'depth', 'Nilai': '6', 'Arti': 'Kedalaman tiap pohon'},
    {'Parameter': 'learning_rate (η)', 'Nilai': '0,05', 'Arti': 'Besar koreksi tiap pohon'},
    {'Parameter': 'loss_function', 'Nilai': 'MultiClass', 'Arti': 'Klasifikasi 4 kelas'},
    {'Parameter': 'random_seed', 'Nilai': '42', 'Arti': 'Agar hasil dapat diulang'},
])
st.write('**75 fitur masukan:** histogram HSV (48) + rata-rata dan simpangan baku HSV (6) '
         '+ rata-rata dan simpangan baku RGB (6) + GLCM (5) + LBP (10).')

# ---------------------------------------------------------------- 4
st.header('4. Basis aturan (10 aturan IF-THEN)')
st.table([
    {'Aturan': 'R1', 'JIKA': 'kelas = grade_a', 'MAKA': 'mutu = tinggi', 'CF pakar': 0.9},
    {'Aturan': 'R2', 'JIKA': 'kelas = grade_b', 'MAKA': 'mutu = sedang', 'CF pakar': 0.8},
    {'Aturan': 'R3', 'JIKA': 'kelas = grade_c', 'MAKA': 'mutu = rendah', 'CF pakar': 0.8},
    {'Aturan': 'R4', 'JIKA': 'kelas = reject', 'MAKA': 'mutu = tidak layak', 'CF pakar': 0.9},
    {'Aturan': 'R5', 'JIKA': 'mutu = tinggi', 'MAKA': 'harga = rentang atas', 'CF pakar': 0.8},
    {'Aturan': 'R6', 'JIKA': 'mutu = sedang', 'MAKA': 'harga = rentang tengah', 'CF pakar': 0.8},
    {'Aturan': 'R7', 'JIKA': 'mutu = rendah', 'MAKA': 'harga = rentang bawah', 'CF pakar': 0.7},
    {'Aturan': 'R8', 'JIKA': 'mutu = tidak layak', 'MAKA': 'saran = pisahkan, jangan dijual sebagai konsumsi', 'CF pakar': 0.9},
    {'Aturan': 'R9', 'JIKA': 'mutu = tinggi', 'MAKA': 'saran = periksa kadar air sebelum transaksi', 'CF pakar': 0.7},
    {'Aturan': 'R10', 'JIKA': 'peluang tertinggi < 0,7', 'MAKA': 'saran = periksa manual oleh pengepul', 'CF pakar': 0.9},
])
st.caption('Nilai CF pakar adalah asumsi awal dan belum divalidasi lewat wawancara pakar. '
           'Rentang harga bersumber dari estimasi satu pengepul di Muna.')

# ---------------------------------------------------------------- 5
st.header('5. Forward chaining')
st.write('Penelusuran dimulai dari **fakta** (kelas dan peluang dari CatBoost). '
         'Aturan yang syaratnya terpenuhi ditembakkan, kesimpulannya menjadi fakta baru, '
         'dan proses diulang sampai tidak ada aturan baru yang cocok.')
st.code('Fakta awal : kelas=grade_a (peluang 0,98)\n'
        'Putaran 1  : R1 cocok -> mutu=tinggi\n'
        'Putaran 2  : R5 cocok -> harga=rentang_atas\n'
        '             R9 cocok -> saran=periksa kadar air\n'
        'Putaran 3  : tidak ada aturan baru -> selesai', language='text')
st.write('R1 menghasilkan "mutu", lalu R5 dan R9 memakainya sebagai syarat. '
         'Rantai inilah yang membedakan forward chaining dari IF-THEN biasa.')

# ---------------------------------------------------------------- 6
st.header('6. Certainty Factor (CF)')
st.latex(r'CF_{aturan} = \min(CF_{premis}) \times CF_{pakar}')
st.latex(r'CF_{gabungan} = CF_1 + CF_2 \times (1 - CF_1)')
st.write('CF premis awal diambil dari peluang CatBoost. Rumus gabungan dipakai bila dua '
         'aturan mendukung kesimpulan yang sama; pada basis aturan saat ini tiap '
         'kesimpulan hanya dihasilkan satu aturan, sehingga rumus ini disiapkan untuk '
         'penambahan aturan.')

st.subheader('Hitung sendiri')
p = st.slider('Peluang CatBoost untuk grade_a', 0.0, 1.0, 0.98, 0.01)
cf_r1 = st.slider('CF pakar R1', 0.0, 1.0, 0.9, 0.05)
cf_r5 = st.slider('CF pakar R5', 0.0, 1.0, 0.8, 0.05)
cf_mutu = p * cf_r1
cf_harga = cf_mutu * cf_r5
st.write(f'- R1: CF(mutu = tinggi) = {p:.2f} x {cf_r1:.2f} = **{cf_mutu:.3f}**')
st.write(f'- R5: CF(harga = rentang atas) = {cf_mutu:.3f} x {cf_r5:.2f} = **{cf_harga:.3f}**')

st.subheader('Contoh penggabungan dua bukti')
a = st.slider('CF bukti 1', 0.0, 1.0, 0.6, 0.05)
b = st.slider('CF bukti 2', 0.0, 1.0, 0.5, 0.05)
st.write(f'CF gabungan = {a:.2f} + {b:.2f} x (1 - {a:.2f}) = **{a + b * (1 - a):.3f}**')

# ---------------------------------------------------------------- 7
st.header('7. Keterbatasan')
st.write('- Peluang CatBoost bukan certainty factor murni; ia dipakai sebagai pendekatan '
         'tingkat keyakinan, dan model dapat terlalu yakin pada foto di luar pola latih.')
st.write('- Sistem hanya menilai ciri visual. Kadar air dan rendemen tidak terlihat di foto.')
st.write('- Data 400 foto dan hanya 80 foto uji, sehingga satu kesalahan menggeser akurasi '
         'sekitar 1,25%.')
st.write('- Nilai CF pakar adalah asumsi awal, dan harga berasal dari satu pengepul.')
