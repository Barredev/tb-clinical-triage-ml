# Arsip v1 — Tugas Akhir / UAS Semester 5 (Kecerdasan Buatan)

Folder ini menyimpan artefak utama asli dari pengerjaan UAS Semester 5 (Kelompok 1, Teknik Informatika, Universitas Kebangsaan Republik Indonesia, Januari 2026) untuk dokumentasi historis dan perbandingan evolusi project ke versi **v2** (root repository).

## Isi Arsip
- `Laporan_SVM_KEL_1.pdf` — Laporan final UAS (PDF).
- `Laporan_AI_Final.docx` — Dokumen sumber laporan final (Word).
- `Rencan Modifikasi.docx` — Dokumen rencana perbaikan preprocessing (SMOTE setelah split, One-Hot Encoding, StandardScaler).
- `Klasifikasi_TBC_dengan_Algoritma_SVM_v1.ipynb` — Notebook versi final UAS v1.

## Mengapa Project Dikembangkan Ulang (v1 → v2)?
Hasil audit teknis terhadap versi v1 menemukan beberapa keterbatasan mendasar:
1. **Dataset awal tidak memiliki sinyal klinis nyata:** Pada dataset sintetis Kaggle `tuberculosis_xray_dataset.csv` (20.000 baris), seluruh 13 fitur gejala berkorelasi nyaris nol (`|r| ≤ 0.011`) terhadap label `Class`. Akurasi 62% pada model baseline disebabkan oleh *data leakage* (SMOTE dijalankan sebelum *train/test split*).
2. **Circular Synthetic Labeling pada v1 final:** Metode "Injeksi Pengetahuan Medis" menimpa label `Class` menggunakan rumus linier dari fitur input + Gaussian noise (`std=0.12`). Akurasi 90% (AUC 0.96) pada v1 mencerminkan SVM mempelajari kembali rumus linier buatan sendiri, bukan validasi klinis nyata.
3. **Bug reproducibility & inkonsistensi:** Pada v1 final, `Night_Sweats` (bobot 0.10) terlewat dimasukkan di Cell 56 dan `model_final.predict(X_test_scaled)` hilang di Cell 58.

Versi **v2** di root repositori ini membangun ulang seluruh pipeline menggunakan **dataset TBC klinis nyata** terkonfirmasi mikrobiologi (*PLOS ONE*, DOI `10.1371/journal.pone.0254002`, CC BY 4.0) dengan arsitektur modular, evaluasi bebas *data leakage*, penyesuaian ambang batas triase WHO (TPP), validasi eksternal lintas-negara (*Leave-One-Country-Out*), dan analisis interpretabilitas klinis.
