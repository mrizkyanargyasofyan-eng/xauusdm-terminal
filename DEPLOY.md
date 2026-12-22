# Panduan Deploy Online 24/7 (Vercel + Railway)

Dengan setup ini, web tetap **aktif 24 jam nonstop** dan bisa dibuka dari **HP kapan saja walau laptop mati**.

## 1. Upload Project ke GitHub
1. Buat repository baru di GitHub (misal `xauusdm-terminal`).
2. Upload folder `d:\forex` (folder `backend\.venv`, `frontend\node_modules`, dan `d:\data backtest` **tidak** perlu ikut di-upload).

## 2. Deploy Backend (FastAPI 24/7) di Railway
1. Buka https://railway.app → login pakai GitHub.
2. Klik **New Project → Deploy from GitHub Repo** → pilih repo kamu.
3. Di **Settings → Root Directory**, isi: `backend`
4. Railway otomatis mendeteksi `Dockerfile` dan menjalankan server 24/7.
5. Tambahkan **Volume** yang di-mount ke `/app/models` agar file `live_trades.json` (riwayat trade live) **tidak hilang saat server restart**.
6. Buka tab **Networking → Generate Domain** lalu salin URL backend kamu (contoh: `https://xauusdm-backend.up.railway.app`).

*(Pastikan memakai plan always-on agar pemantau `M1/M3` & `TP/SL` tidak pernah "tidur".)*

## 3. Deploy Frontend (Next.js) di Vercel
1. Buka https://vercel.com → login pakai GitHub.
2. Klik **Add New → Project** → pilih repo yang sama.
3. Di **Root Directory**, isi: `frontend`
4. Di **Environment Variables**, tambahkan:
   - Key: `NEXT_PUBLIC_API_URL`
   - Value: `https://xauusdm-backend.up.railway.app` *(ganti dengan URL Railway kamu, tanpa `/` di akhir)*
5. Klik **Deploy**.

## 4. Buka di HP Seperti Aplikasi
1. Buka link Vercel kamu di Chrome (Android) atau Safari (iPhone).
2. Pilih menu browser → **Add to Home Screen** (*Tambahkan ke Layar Utama*).
3. Aplikasi siap dipantau 24/7!
