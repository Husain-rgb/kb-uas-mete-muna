import streamlit as st

st.set_page_config(page_title='Etika dan SDGs', layout='wide')
st.title('Etika, Risiko, dan Keberlanjutan')

st.header('1. Bias data')
st.write('- Seluruh foto diambil di Kabupaten Muna dengan satu cara pemotretan '
         '(dari atas, latar polos). Foto dengan latar atau cahaya lain dapat '
         'diprediksi keliru, bahkan dengan peluang tinggi.')
st.write('- Data berasal dari sumber yang terbatas, sehingga belum mewakili '
         'seluruh kebun atau musim panen.')
st.write('- Pembagian data latih dan uji dilakukan acak per foto, bukan per batch.')
st.write('**Mitigasi:** keterbatasan dicantumkan terbuka, pengguna diarahkan '
         'memotret sesuai panduan, dan data ditambah dari lebih banyak sumber '
         'pada pengembangan berikutnya.')

st.header('2. Privasi data')
st.write('Foto hanya memuat gelondong dan latar, tanpa wajah, nama, atau lokasi '
         'pribadi petani. Aplikasi tidak menyimpan foto yang diunggah. Pengelolaan '
         'data mengikuti prinsip UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi.')

st.header('3. Risiko salah prediksi')
st.table([
    {'Kesalahan': 'Gelondong bermutu dinilai rendah',
     'Dampak': 'Petani menjual lebih murah dari seharusnya',
     'Mitigasi': 'Tampilkan CF dan peluang; sarankan pemeriksaan manual'},
    {'Kesalahan': 'Gelondong rusak dinilai bermutu tinggi',
     'Dampak': 'Pembeli dirugikan atau transaksi bermasalah',
     'Mitigasi': 'Saran periksa kadar air; keputusan akhir tetap oleh manusia'},
    {'Kesalahan': 'Model terlalu yakin pada foto di luar pola latih',
     'Dampak': 'Hasil salah terlihat meyakinkan',
     'Mitigasi': 'Aturan R10 (periksa manual) dan peringatan di aplikasi'},
])
st.write('Sistem ini **alat bantu**, bukan penentu harga atau keputusan transaksi. '
         'Harga bersifat estimasi dari satu pengepul dan dapat berubah.')

st.header('4. Keterbatasan penilaian')
st.write('Sistem hanya menilai ciri visual. Kadar air dan rendemen, yang '
         'memengaruhi harga gelondong, tidak terlihat di foto.')

st.header('5. Kaitan dengan SDGs')
st.table([
    {'Tujuan': 'SDG 8: Pekerjaan layak dan pertumbuhan ekonomi',
     'Kaitan': 'Penilaian mutu yang objektif membantu petani mendapat patokan harga '
               'dan memperkuat posisi tawar.'},
    {'Tujuan': 'SDG 12: Konsumsi dan produksi yang bertanggung jawab',
     'Kaitan': 'Pemilahan mutu membantu mengurangi gelondong rusak yang terjual '
               'tanpa disortir.'},
])
