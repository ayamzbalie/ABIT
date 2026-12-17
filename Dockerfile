# AyamBit — Hugging Face Spaces (Docker SDK)
# Space jalan di port 7860. Model BitNet b1.58 2B4T (~1,2 GB) diunduh dan
# bitnet.cpp di-build saat image dibuat, jadi startup tinggal jalanin server.
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      git cmake build-essential clang ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces menjalankan container sebagai user 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    AYAMBIT_HOST=0.0.0.0 \
    AYAMBIT_PORT=7860 \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# 1. Kode inference resmi Microsoft + dependensi setup-nya.
RUN git clone --recursive --depth 1 https://github.com/microsoft/BitNet.git bitnet.cpp \
 && pip install --no-cache-dir -r bitnet.cpp/requirements.txt "huggingface_hub[cli]"

# 2. Download model GGUF resmi, lalu build llama-cli (jalur resmi README BitNet).
RUN cd bitnet.cpp \
 && huggingface-cli download microsoft/BitNet-b1.58-2B-4T-gguf \
      --local-dir models/BitNet-b1.58-2B-4T \
 && python setup_env.py -md models/BitNet-b1.58-2B-4T -q i2_s \
 && test -x build/bin/llama-cli \
 && test -s models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf

# 3. Aplikasi AyamBit (UI + server.py + knowledge contoh).
COPY --chown=user:user index.html style.css app.js server.py ./
COPY --chown=user:user knowledge/ ./knowledge/

ENV AYAMBIT_BIN=/home/user/app/bitnet.cpp/build/bin/llama-cli \
    AYAMBIT_MODEL=/home/user/app/bitnet.cpp/models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf

EXPOSE 7860
CMD ["python3", "server.py"]
