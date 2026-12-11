# Daily Stock Pattern Scanner BEI — Cloud MVP

Aplikasi Streamlit untuk screening eksperimental 7 pola bullish BEI menggunakan CSV OHLCV gabungan.

## Deploy ke Streamlit Community Cloud
1. Upload seluruh file di folder ini ke root sebuah repository GitHub.
2. Buka https://share.streamlit.io/ dan masuk.
3. Pilih **Create app** → **Yup, I have an app**.
4. Pilih repository, branch `main`, dan file `streamlit_app.py`.
5. Klik **Deploy**. Setelah selesai, buka URL `*.streamlit.app` dari Android.

## Format CSV
Kolom wajib: `date,ticker,open,high,low,close,volume`.
Kolom opsional: `value,frequency,adj_close`.
Satu baris untuk satu ticker pada satu tanggal perdagangan. Tanggal `YYYY-MM-DD`; desimal gunakan titik.

## Batasan
- Deteksi pola masih heuristik/eksperimental, belum tervalidasi melalui backtesting.
- `BUY candidate` bukan rekomendasi beli. Konfirmasi chart dan manajemen risiko tetap diperlukan.
- Label SELL belum tersedia sebagai sinyal exit.
- Universe saham hanya seluas ticker yang ada di CSV yang diunggah.
- Belum ada API otomatis, database permanen, master aksi korporasi, atau validasi suspensi BEI.
- File CSV diproses dalam sesi aplikasi; jangan mengunggah data rahasia atau data yang lisensinya tidak mengizinkan pemrosesan di cloud.
- Untuk data pasar berlisensi, pastikan kontrak vendor mengizinkan penyimpanan/pemrosesan pada layanan cloud pihak ketiga.
