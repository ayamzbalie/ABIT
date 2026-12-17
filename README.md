# AyamBit — Chat AI Lokal BitNet

Aplikasi chat ala ChatGPT yang otaknya **Microsoft BitNet b1.58 2B4T** — model AI
1.58-bit open-source yang jalan **100% lokal di CPU**. Tanpa internet saat dipakai,
tanpa API key, **tanpa limit kuota**. Sekali setup, gratis selamanya.

> Catatan: ini aplikasi **lokal**, bukan situs statis. File HTML/CSS/JS-nya butuh
> `server.py` (Python) + model BitNet di komputer yang sama. GitHub Pages hanya
> tempat menyimpan kodenya, tidak bisa menjalankan modelnya.

## Cara jalanin (setelah setup)

```bash
python3 server.py
```

Lalu buka **http://localhost:8765** di browser. Selesai.

## Setup pertama kali

Butuh: Python 3, git, cmake, compiler C++ (g++/clang), koneksi internet untuk
download awal (±1,2 GB).

```bash
# 1. Ambil kode inference resmi Microsoft (bitnet.cpp)
git clone --recursive https://github.com/microsoft/BitNet.git bitnet.cpp
cd bitnet.cpp

# 2. Siapkan environment Python untuk script setup-nya
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt "huggingface_hub[cli]"

# 3. Download model GGUF resmi + build (jalur resmi README BitNet)
huggingface-cli download microsoft/BitNet-b1.58-2B-4T-gguf --local-dir models/BitNet-b1.58-2B-4T
python setup_env.py -md models/BitNet-b1.58-2B-4T -q i2_s
cd ..
```

Modelnya sekitar 1,2 GB (termasuk embedding) dan binary `llama-cli` hasil
build ada di `bitnet.cpp/build/bin/`. Server AyamBit otomatis menemukan binary
dan file `.gguf`-nya. Kalau lokasinya beda, arahkan manual:

```bash
AYAMBIT_BIN=/path/ke/llama-cli AYAMBIT_MODEL=/path/ke/model.gguf python3 server.py
```

Alternatif download model manual: ambil file `.gguf` dari
https://huggingface.co/microsoft/BitNet-b1.58-2B-4T-gguf lalu taruh di folder
`models/` di sebelah `server.py`.

## Deploy ke Hugging Face Spaces

Sudah disiapkan: `Dockerfile` (build bitnet.cpp + download model saat image
dibuat, server jalan di `0.0.0.0:7860`) dan `README.huggingface.md`
(frontmatter Spaces: `sdk: docker`, `app_port: 7860`).

1. Buat akun Hugging Face, lalu Space baru dengan SDK **Docker**.
2. Upload isi folder ini ke repo Space, dengan `README.huggingface.md`
   diganti nama jadi `README.md` di repo Space.
3. Tunggu build selesai (download model + compile, lumayan lama), lalu buka
   `https://<username>-<nama-space>.hf.space`.

Catatan: Space gratis tidur kalau lama tidak dibuka, dan file state
(`memory.json`, `settings.json`, knowledge tambahan) tidak persisten antar
restart. Vercel tidak cocok untuk ini (serverless, batas ukuran/waktu fungsi).

## Mode admin

User biasa hanya melihat chat. Panel Knowledge/Memory/Pengaturan khusus
admin: buka `http://localhost:8765/?admin=1`.

Untuk deploy publik, pasang token agar endpoint admin
(`/api/knowledge`, `/api/memory`, `/api/settings`) terkunci:

```bash
AYAMBIT_ADMIN_TOKEN=token-rahasia-kamu python3 server.py
```

UI akan meminta token itu sekali (disimpan di sessionStorage browser) dan
mengirimnya sebagai header `X-Admin-Token`; request tanpa token yang cocok
ditolak 403. Tanpa env token, mode admin bebas — cocok untuk lokal sendiri,
jangan dipakai di server publik. Endpoint chat/status selalu publik.

## Fitur

- UI chat dark mode ala ChatGPT (orisinal): sidebar riwayat, bubble chat,
  markdown + blok kode, indikator mengetik, jawaban streaming
- **RAG lokal**: dokumen `.md`/`.txt` di folder `knowledge/` (atau tambah lewat
  panel admin Knowledge: tempel teks / upload file) diindeks dengan **BM25 murni
  Python**; chunk paling relevan disuntikkan ke prompt dan jawaban menampilkan
  chip "Memakai N sumber" yang bisa diklik untuk melihat kutipannya
- **Memory jangka panjang**: fakta tentang user tersimpan di `memory.json` dan
  disuntikkan ke system prompt. Sebagian tercatat otomatis dari chat
  ("nama saya …", "saya suka …", "tolong ingat …"), sisanya bisa ditambah/hapus
  manual di panel admin Memory
- **System prompt singkat**: bawaan cuma 3 kalimat (identitas + jawab singkat
  dalam bahasa user + pakai konteks). Prompt panjang "AyamBit Pro" versi lama
  ternyata dibeo berulang-ulang oleh model 2B dan tidak dijawab, jadi tidak
  lagi jadi bawaan; admin tetap bisa bereksperimen lewat panel Pengaturan,
  tapi prompt pendek jauh lebih nurut di model sekecil ini. Template chat
  resmi BitNet (`Human: ... BITNETAssistant:`) mengabaikan peran system,
  jadi instruksi singkat digabung ke awal prompt
- **Sapaan & tool dijawab langsung**: "hai", hitungan, dan tanggal/jam
  dijawab dari hasil pasti tanpa menunggu model
- **Pengaturan generasi** dari UI: temperature, max tokens, top-p (tersimpan di
  `settings.json`, diteruskan ke llama-cli)
- **Tools aman**: kalkulator (evaluasi ekspresi matematika via AST terbatas,
  mis. "Berapa 1234 × 56?") dan tanggal/waktu sekarang ("sekarang tanggal
  berapa?"). Hasil tool ditampilkan sebagai chip di jawaban dan disuntikkan ke
  konteks model
- **Ringkasan riwayat**: pesan lama yang terpotong context 4K diringkas secara
  ekstraktif (kalimat pertama tiap pesan) dan tetap dibawa sebagai konteks
- Riwayat chat tersimpan di localStorage browser; bisa chat baru & hapus chat
- Enter kirim, Shift+Enter baris baru; responsif di HP
- Badge status model (siap/belum) dari endpoint `/api/status`
- Server Python stdlib saja — tidak perlu `pip install` apa pun untuk servernya

## Keterbatasan (jujur)

- **Kualitas kelas model 2B**: enak buat chat ringan, ringkasan, ide, dan kode
  sederhana. Untuk coding kompleks/reasoning dalam, model besar tetap menang.
  Bahasa Indonesianya juga lemah — jawaban kadang kacau/repetitif meski konteks
  RAG/tool/memory sudah disuntikkan dengan benar; chip sumber/tool di UI tetap
  menampilkan data pastinya.
- **RAG-nya BM25 (kata kunci), bukan embedding semantik**: dokumen ketemu kalau
  kata-katanya mirip pertanyaan. Sinonim/parafrase jauh bisa tidak terambil.
- **Context 4.096 token**: riwayat panjang diringkas/dipotong otomatis; file
  kode raksasa tidak muat sekali baca.
- **Kecepatan CPU**: tergantung prosesor, umumnya belasan token/detik di laptop
  modern. Jawaban panjang terasa menunggu — makanya ada streaming.
- Satu inference dalam satu waktu (antre), karena CPU dipakai penuh.

## Struktur file

| File | Isi |
|---|---|
| `index.html`, `style.css`, `app.js` | UI chat + panel Knowledge/Memory/Pengaturan |
| `server.py` | Server lokal + RAG BM25 + memory + tools + jembatan ke bitnet.cpp |
| `knowledge/*.md` | Dokumen bahan RAG (contoh bawaan disertakan) |
| `knowledge_index.json` | Indeks BM25 hasil generate (tidak ikut repo) |
| `memory.json`, `settings.json` | Memory & pengaturan user (tidak ikut repo) |
| `bitnet.cpp/` | Kode inference Microsoft (hasil clone, tidak ikut repo) |
| `models/*.gguf` | Bobot model (download sendiri, tidak ikut repo) |
| `Dockerfile`, `.dockerignore` | Paket deploy Hugging Face Spaces (port 7860) |
| `README.huggingface.md` | README khusus repo Space (frontmatter Docker) |
