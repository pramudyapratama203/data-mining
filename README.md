# Final Project Data Mining — Aplikasi Streamlit (Association Rules Analysis)

Aplikasi Streamlit untuk analisis **Market Basket Analysis (Association Rules)** pada **Anonymous Transactional Dataset** (`Transactions.csv` dan `Products.csv`), disusun mengikuti *Panduan Final Project Data Mining [UPDATED]*.

## Struktur Folder
```text
data-mining/
├── app.py                  # Aplikasi utama Streamlit (CRISP-DM lengkap)
├── requirements.txt        # Dependensi Python
├── README.md               # Panduan menjalankan aplikasi
└── data/
    └── Anonymous Transactional Dataset/
        ├── Transactions.csv
        └── Products.csv
```

## Cara Menjalankan di Lokal
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Jika `Transactions.csv` dan `Products.csv` tidak ada di folder lokal (misal saat di-deploy ke Streamlit Community Cloud), Anda juga dapat mengunggah file `.zip` atau kedua file `.csv` langsung melalui sidebar.

## Fitur Utama (Sesuai Matriks Penilaian Panduan)
1. **Overview & Kasus** — Latar belakang, rumusan masalah, tujuan, alasan pemilihan task *Association Rules Analysis*, dan KPI dataset.
2. **Data Understanding & EDA** — Audit missing value, duplikat, anomali `TotalAmount = 0` (`UseLoyaltyCard = 1`), typo varian (`Ice Houesblend`), distribusi outlet, tren bulanan, jam sibuk, heatmap hari × jam, metode pembayaran, kategori, dan top produk.
3. **Data Preparation** — Dokumentasi tahapan preprocessing beserta alasan, mapping 100% item ke master produk, pemisahan loyalty gratis, filter transaksi multi-item, dan encoding one-hot.
4. **Modeling (Association Rules)** — Pilihan level analisis (**Kategori Produk** / **Item Spesifik**), perbandingan algoritma **FP-Growth** vs **Apriori** (termasuk waktu eksekusi), slider `min_support`, `min_confidence`, `min_lift`, dan export CSV.
5. **Evaluation & Validation** — Scatter plot Support vs Confidence, bar chart Top Lift, heatmap Lift antar kategori, graf jaringan asosiasi, serta validasi **Temporal Train-Test Split** (75%/25%) untuk memastikan konsistensi rules tanpa *data leakage*.
6. **Pembahasan & Kesimpulan** — Interpretasi otomatis dari data & rules aktif, rekomendasi strategi bisnis, kesimpulan, dan saran.

## Catatan Pengumpulan
Sesuaikan penamaan file sesuai format panduan:
- `FP-DM-[KELAS]-[NO. KELOMPOK]-REPORT.pdf`
- `FP-DM-[KELAS]-[NO. KELOMPOK]-DATASET.csv` (atau `.zip`)
- `FP-DM-[KELAS]-[NO. KELOMPOK]-KODEPROGRAM.py` (rename `app.py` jika diminta)
- `FP-DM-[KELAS]-[NO. KELOMPOK]-LINKSTREAMLIT.pdf`
