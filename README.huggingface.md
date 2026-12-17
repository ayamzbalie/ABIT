---
title: AyamBit
emoji: 🐥
colorFrom: yellow
colorTo: orange
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Chat AI BitNet b1.58 2B4T lokal di CPU, plus RAG dan memory
---

# AyamBit

Chat AI ala ChatGPT yang otaknya **Microsoft BitNet b1.58 2B4T** — model
1.58-bit yang jalan di CPU, ditambah RAG lokal (BM25), memory jangka panjang,
tools kalkulator/tanggal, dan system prompt "AyamBit Pro".

Catatan jujur: ini model kelas 2B. Enak buat chat ringan, ringkasan, dan ide;
bahasa Indonesianya lemah dan jawabannya kadang berputar-putar. Space gratis
juga tidur kalau lama tidak dibuka — pengunjung pertama menunggu dia bangun.

Kode sumber dan cara jalanin lokal: lihat `README.md` di repo GitHub-nya.
File ini khusus untuk Hugging Face Spaces: saat membuat Space, file ini
dipakai sebagai `README.md` di repo Space (frontmatter di atas yang
memberitahu Hugging Face untuk memakai Docker dan port 7860).
