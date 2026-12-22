# Prediksi kebisingan airfoil dan optimasi campuran beton

Saya [Fazle Mawla Wahyuhanda](https://github.com/elzaff), mahasiswa Rekayasa Kecerdasan Artifisial di Institut Teknologi Sepuluh Nopember. Saya tertarik pada cara menilai model ketika kondisi pengujian berbeda dari data latih.

[Laporan](report.pdf) memuat metode, hasil, dan batas penggunaan model. Saya memakai dua dataset UCI berlisensi CC BY 4.0. [Sumber dan perubahan format data](data/README.md).

## Hasil

- [Q1. Airfoil](q1/airfoil.ipynb). Saya mengelompokkan seluruh frekuensi dari satu konfigurasi dalam satu *fold*. Pada lima pembagian data, rata-rata MAE mencapai 1,256 dB. Tanpa contoh *chord* terpendek, MAE naik menjadi 5,31 dB.
- [Q2. Beton](q2/concrete.ipynb). Campuran paling hemat yang mencapai 40 MPa pada umur 28 hari memakai 141,9 kg semen per m3. Hasil ukurnya 44,61 MPa. Usulan 139,9 kg/m3 baru berupa opsi percobaan. Prediksinya hanya 34,74 MPa.

## Cara menjalankan

Saya memakai Python 3.12 dan CPU. Dari folder utama, jalankan:

```sh
python -m venv .venv
```

Aktifkan environment dengan `.venv\Scripts\Activate.ps1` di PowerShell atau `source .venv/bin/activate` di Linux dan macOS. Pasang dependensi dengan `python -m pip install -r requirements.txt`.

Buka notebook di VS Code dengan ekstensi Jupyter, pilih kernel `.venv`, lalu pilih **Restart Kernel** dan **Run All**. Keduanya bisa berjalan terpisah. Simpan [candidate_search.py](q2/candidate_search.py) di folder yang sama dengan notebook Q2. File ini berisi fungsi pencarian resep. Kedua notebook sudah memuat hasil dan grafik.

## Penggunaan AI

Saya memakai ChatGPT dan Codex untuk membantu menulis dan memeriksa kode, menganalisis data, serta mencari dan membahas *paper*. Hasil diskusi itu membantu saya memilih fitur dan cara validasi. Di Q1, saya membagi data per konfigurasi. Di Q2, saya memeriksa kemiripan resep baru dengan resep yang sudah diuji.
