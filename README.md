# Asah — Stable Diffusion Image Suite

Aplikasi generasi dan penyuntingan gambar menggunakan **Stable Diffusion 1.5**, Diffusers, dan Streamlit. Dibuat untuk proyek Image Generation BFGAI program Asah oleh **Dzaki Ghatfaan Abhipraya**.

## Fitur

- Text-to-image Simple dan Advanced.
- Eksperimen CFG, inference steps, scheduler, serta batch empat gambar.
- Inpainting manual untuk menambahkan reruntuhan satelit.
- Mask otomatis memakai **CIDAS/clipseg-rd64-refined** dan inpainting lanjutan.
- Outpainting ke kanan, penambahan bendera, serta Zoom Out bertahap empat sisi.
- Two-stage generation: text-to-image Base dilanjutkan Img2Img dengan strength kecil.

## Model

| Penggunaan | Checkpoint |
|---|---|
| Base / Img2Img | `stable-diffusion-v1-5/stable-diffusion-v1-5` |
| Inpainting | `stable-diffusion-v1-5/stable-diffusion-inpainting` |
| Segmentasi | `CIDAS/clipseg-rd64-refined` |

Refiner menggunakan checkpoint Base yang sama melalui Img2Img; bukan SDXL Refiner. Pipeline membatasi model aktif untuk mengurangi penggunaan RAM/VRAM. Unduhan model berukuran beberapa GB tidak dimasukkan ke repo.

## Struktur

```text
Pipeline_submission_BFGAI_Dzaki_Ghatfaan_Abhipraya_REVISI_4.ipynb
Streamlit_submission_BFGAI_Dzaki_Ghatfaan_Abhipraya.ipynb
app.py              # diekstrak dari cell writefile notebook Streamlit
logic.py            # diekstrak berurutan termasuk append cell
requirements.txt
.env.example
```

File aplikasi di repo diambil dari notebook Streamlit yang dikemas, bukan dari salinan lama di drive E. Notebook Pipeline dan aplikasi adalah dua alur berbeda; kesamaan parameter tidak menjamin hasil identik bila scheduler, precision, versi pustaka, atau input berubah.

## Menjalankan Pipeline di Colab

1. Upload notebook Pipeline ke Colab.
2. Aktifkan runtime GPU; eksperimen terakhir menggunakan Tesla T4.
3. Jalankan cell dari atas ke bawah dan periksa output setiap tahap.
4. Simpan/unduh notebook setelah output selesai.

Advanced terpilih memakai **150 steps, CFG 11, seed 222, PNDM**. Inpainting manual memakai **seed 9, 50 steps, CFG 9, strength 1, DDIM**, dengan mask persegi panjang. Untuk parameter dan prompt lengkap, kode notebook menjadi acuan utama.

## Menjalankan Streamlit secara lokal

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Pasang build PyTorch yang sesuai perangkat melalui petunjuk resmi PyTorch. CPU dapat sangat lambat; GPU direkomendasikan. Dependensi menggunakan batas versi luas dari proyek asli sehingga kompatibilitas semua versi mendatang belum dijamin.

## Streamlit melalui Colab dan Ngrok

Upload notebook Streamlit, aktifkan GPU, lalu jalankan cell berurutan. Notebook menulis `logic.py`/`app.py`, menjalankan server, dan membuat tunnel. Masukkan **NGROK_AUTHTOKEN** melalui Colab Secrets, environment variable, atau input rahasia `getpass` saat diminta. `app.py` lokal tidak membutuhkan Ngrok untuk akses localhost.

Ngrok hanya menyediakan akses ke server; tidak mengubah hasil generasi. Jangan commit token, konfigurasi akun Ngrok, file `.env`, atau `.streamlit/secrets.toml`. File `.env.example` adalah contoh nama variabel; aplikasi tidak otomatis memuat `.env` tanpa konfigurasi tambahan.

## Reproduksibilitas dan keterbatasan

- Seed sama hanya satu bagian reproduksibilitas. Catat checkpoint/revision, dtype, scheduler/config, generator device, ukuran, prompt, dan versi pustaka.
- Output tersedia di notebook; bukan berarti semua cell berasal dari satu eksekusi kernel bersih. Definisi helper outpainting sudah ada dalam salinan terbaru; pertahankan definisi tersebut sebelum pemanggilannya.
- Output fotorealistis, bentuk satelit, pola bendera, serta sambungan outpainting masih perlu pemeriksaan visual. Tidak ada klaim seluruh kriteria Advanced sudah disetujui reviewer.
- Review terbaru meminta peningkatan realisme Advanced dan kejelasan satelit rusak. Hasil revisi adalah kandidat submission, bukan jaminan lulus.
- Metrik perubahan piksel pada Refiner menunjukkan perbedaan, bukan skor kualitas.
- Pipeline dan Streamlit tidak otomatis tersinkron jika salah satu notebook diubah; bandingkan alur dan parameter sebelum demo.

## Video, bobot, dan hak penggunaan

Video demo dan ZIP submission disimpan lokal, tidak dimasukkan ke Git. Tambahkan tautan demo sendiri setelah memilih lokasi publik dan meninjau privasinya. Cache pretrained model, hasil generasi runtime, dan rekaman mentah juga tidak disertakan. Ikuti lisensi checkpoint Stable Diffusion, CLIPSeg, dataset, dan pustaka yang digunakan. Tidak ada lisensi baru yang diberikan untuk aset pihak ketiga.

## Proses pengerjaan dan revisi

Pengerjaan dimulai dari template Pipeline dan Streamlit: memuat checkpoint, membuat Simple/Advanced dengan seed yang dicatat, membandingkan CFG dan inference steps, menguji scheduler, lalu menghasilkan batch empat gambar. Editing dilanjutkan menggunakan mask manual dan CLIPSeg sebelum perluasan kanvas.

Review awal meminta Simple yang lebih mendekati ilustrasi referensi dan implementasi Streamlit sesuai template. Review berikutnya menekankan realisme Advanced serta objek satelit rusak yang dapat dikenali. Eksperimen dilakukan dengan parameter dan prompt yang dicatat; angka steps atau CFG lebih tinggi tidak selalu menghasilkan gambar lebih baik.

Pada inpainting, beberapa kandidat berubah menjadi puing abstrak atau piring antena. Preview mask dan output mentah diperiksa, kemudian mask persegi panjang yang lebih lapang serta prompt panel/rangka rusak dipilih. Pada outpainting, konteks satelit sempat menghasilkan objek tambahan. Kanvas latar disiapkan tanpa menyalin pola panel, kemudian crop bendera menggunakan padding tanpa mengubah rasio gambar. Pipeline dilanjutkan dengan Zoom Out dan Refiner pada gambar baru.

Notebook akhir menyimpan output yang diamati selama proses tersebut. Sebagian cell dieksekusi ulang secara interaktif; riwayat ini tidak disamakan dengan bukti Run All pada environment baru. Status review revisi terakhir belum dicatat sebagai lulus. Langkah berikutnya adalah pengujian dari kernel kosong, pemeriksaan sinkronisasi konfigurasi aplikasi, dan dokumentasi hasil review terbaru.


## Penulis dan kontak

**Dzaki Ghatfaan Abhipraya**  
GitHub: [XakiTooo](https://github.com/XakiTooo)  
Email: [dghatfaan@gmail.com](mailto:dghatfaan@gmail.com)

Repositori ini mendokumentasikan proyek pembelajaran. Angka evaluasi, temuan visual, dan catatan review disajikan sesuai artefak tersimpan; materi pihak ketiga mengikuti ketentuan sumbernya.
