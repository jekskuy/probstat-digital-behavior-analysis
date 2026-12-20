# Digital Behavior & Internet Addiction — Statistical Analysis (2026)

Proyek tugas besar Probabilitas dan Statistika yang menganalisis pola penggunaan internet, durasi penggunaan AI, skor **Internet Addiction Test (IAT)**, dan pengalaman penipuan SMS/WhatsApp berdasarkan survei tahun 2026.

## Analisis

- Pembersihan data dan pengodean variabel survei.
- Statistika deskriptif dan visualisasi data (histogram, boxplot, diagram batang, scatter plot).
- Interval kepercayaan 95% untuk rata-rata IAT, proporsi korban, dan variansi IAT, termasuk pemeriksaan bootstrap.
- Pengujian hipotesis: uji z, Welch t-test, chi-square, uji F, serta ANOVA dan Welch ANOVA.
- Regresi linear sederhana dan berganda, termasuk pemeriksaan residual, heteroskedastisitas, dan galat baku robust HC3.

## Struktur proyek

```text
Tubes_Probstat_2026.ipynb  # Notebook utama
src/                       # Modul-modul analisis Python
requirements.txt           # Dependensi Python
.gitignore                 # Mencegah data survei dan file lokal terunggah
```

## Cara menjalankan

1. Siapkan Python 3.11+ dan environment virtual bila diperlukan.
2. Pasang library melalui `pip install -r requirements.txt`.
3. Letakkan dataset survei yang **diizinkan untuk digunakan** pada folder utama dengan nama persis `Data Survei Tugas Besar Probstat 2026 (Fase 2).xlsx`.
4. Buka `Tubes_Probstat_2026.ipynb` dari folder utama proyek (working directory proyek), pilih kernel Python yang sudah dipasang dependensinya, lalu jalankan semua sel secara berurutan.

**Catatan:** Dataset survei asli **tidak disertakan** pada repository publik untuk melindungi privasi responden dan menghormati pembatasan penggunaan data. Notebook yang dipublikasikan juga telah dibersihkan dari output eksekusi yang tersimpan. Untuk mereproduksi hasil, diperlukan akses yang sah ke dataset asli.

## Batasan interpretasi

Hasil penelitian bersifat asosiasi statistik, bukan bukti hubungan sebab-akibat. Keterwakilan survei terhadap seluruh populasi Indonesia tidak dapat diasumsikan tanpa informasi tentang desain sampling. Durasi yang berasal dari kategori kuesioner menggunakan nilai perwakilan kategori.
