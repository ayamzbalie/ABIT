#!/usr/bin/env python3
"""AyamBit — server chat lokal BitNet (Python stdlib saja).

Fitur "otak tambahan" (semua lokal, tanpa API eksternal, tanpa pip install):
  - RAG: dokumen di folder knowledge/ diindeks BM25 murni Python, chunk paling
    relevan disuntikkan ke prompt dengan sitasi sumber.
  - Memory jangka panjang: fakta tentang user di memory.json, disuntikkan ke
    system prompt. Sebagian diekstrak otomatis dari chat ("nama saya ...").
  - System prompt + pengaturan generasi (temperature/max tokens/top-p) dari UI,
    tersimpan di settings.json.
  - Ringkasan ekstraktif pesan lama yang terpotong context 4096.
  - Tools aman: kalkulator (evaluasi AST terbatas) + tanggal/waktu sekarang.

Jalankan:  python3 server.py
Lalu buka: http://localhost:8765

Konfigurasi lewat environment variable (opsional):
  AYAMBIT_HOST   alamat bind server (default 127.0.0.1; hosting pakai 0.0.0.0)
  AYAMBIT_PORT   port server (default 8765, atau PORT dari hosting)
  AYAMBIT_BIN    path binary inference bitnet.cpp (llama-cli)
  AYAMBIT_MODEL  path file model .gguf
  AYAMBIT_THREADS jumlah thread CPU (default: semua core, maks 8)
  AYAMBIT_ADMIN_TOKEN token untuk endpoint admin (knowledge/memory/settings).
                 Bila diset, request admin wajib header X-Admin-Token yang cocok;
                 bila kosong, admin bebas (pemakaian lokal sendiri).
                 Endpoint chat/status selalu publik. UI admin dibuka via ?admin=1.
"""
import ast
import hmac
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

ROOT = Path(__file__).resolve().parent
HOST = os.environ.get("AYAMBIT_HOST", "127.0.0.1")
PORT = int(os.environ.get("AYAMBIT_PORT") or os.environ.get("PORT", "8765"))
THREADS = os.environ.get("AYAMBIT_THREADS", str(min(8, os.cpu_count() or 4)))
ADMIN_TOKEN = os.environ.get("AYAMBIT_ADMIN_TOKEN", "")
ADMIN_PATHS = ("/api/knowledge", "/api/memory", "/api/settings")
CTX = 4096
LOCK = threading.Lock()        # satu inference dalam satu waktu (CPU)
STATE_LOCK = threading.Lock()  # jaga file state (settings/memory/indeks)

KNOWLEDGE_DIR = ROOT / "knowledge"
INDEX_FILE = ROOT / "knowledge_index.json"
MEMORY_FILE = ROOT / "memory.json"
SETTINGS_FILE = ROOT / "settings.json"

BIN_CANDIDATES = [
    os.environ.get("AYAMBIT_BIN", ""),
    str(ROOT / "bitnet.cpp" / "build" / "bin" / "llama-cli"),
    str(ROOT / "bitnet.cpp" / "build" / "bin" / "main"),
    str(ROOT / "build" / "bin" / "llama-cli"),
]
MODEL_CANDIDATES = [
    os.environ.get("AYAMBIT_MODEL", ""),
    str(ROOT / "models" / "ggml-model-i2_s.gguf"),
    str(ROOT / "models" / "BitNet-b1.58-2B-4T" / "ggml-model-i2_s.gguf"),
    str(ROOT / "models" / "bitnet-b1.58-2B-4T.gguf"),
    str(ROOT / "model.gguf"),
]

# System prompt SENGAJA pendek: model 2B membeo instruksi panjang.
# Template chat resmi BitNet b1.58 2B4T (tokenizer.chat_template di GGUF):
#   Human: {user}\n\nBITNETAssistant: {eos}{assistant}{eos}
# Peran "system" diabaikan template itu, jadi instruksi singkat ini
# digabung ke awal prompt user, bukan lewat -sys.
DEFAULT_SYSTEM = (
    "You are AyamBit, a helpful local AI assistant. "
    "Answer briefly and clearly in the user's language. "
    "If context is given, answer from it. If you are unsure, say so."
)
# Prompt "Pro" versi panjang lama: jangan dipakai default (dibeo model 2B),
# disimpan di README sebagai opsi eksperimen admin.
OLD_PRO_SYSTEM_MARKER = "AyamBit Pro, an advanced and careful AI assistant"
DEFAULT_SETTINGS = {
    "system_prompt": DEFAULT_SYSTEM,
    "temperature": 0.5,
    "max_tokens": 192,
    "top_p": 0.9,
}


def find(candidates, pattern=None):
    for c in candidates:
        if c and Path(c).is_file():
            return c
    if pattern:
        for p in sorted(ROOT.rglob(pattern)):
            if ".git" not in str(p):
                return str(p)
    return None


def binary_path():
    b = find(BIN_CANDIDATES, "llama-cli")
    return b


def model_path():
    m = find(MODEL_CANDIDATES)
    if m:
        return m
    # Fallback pencarian rekursif: WAJIB file besar. Tanpa filter ini server
    # bisa nyangkut ke ggml-vocab-*.gguf (file vocab kecil bawaan llama.cpp
    # di bitnet.cpp/3rdparty) lalu status bilang "siap" padahal model asli
    # belum ada / belum lengkap -> llama-cli gagal load -> jawaban kosong.
    cands = [p for p in ROOT.rglob("*.gguf")
             if ".git" not in str(p) and "vocab" not in p.name.lower()
             and p.stat().st_size > 500_000_000]
    if cands:
        return str(max(cands, key=lambda p: p.stat().st_size))
    return None


# ---------------------------------------------------------------- state files
def load_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def save_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def get_settings():
    s = dict(DEFAULT_SETTINGS)
    s.update(load_json(SETTINGS_FILE, {}))
    s["temperature"] = min(2.0, max(0.0, float(s["temperature"])))
    s["top_p"] = min(1.0, max(0.05, float(s["top_p"])))
    s["max_tokens"] = int(min(1024, max(32, int(s["max_tokens"]))))
    s["system_prompt"] = str(s["system_prompt"])[:4000] or DEFAULT_SYSTEM
    if OLD_PRO_SYSTEM_MARKER in s["system_prompt"]:
        s["system_prompt"] = DEFAULT_SYSTEM  # migrasi dari prompt panjang lama
    return s


def get_memory():
    data = load_json(MEMORY_FILE, {"facts": []})
    facts = data.get("facts", []) if isinstance(data, dict) else []
    return [f for f in facts if isinstance(f, dict) and f.get("text")]


def add_fact(text, source="manual"):
    text = re.sub(r"\s+", " ", str(text)).strip(" .")[:240]
    if len(text) < 3:
        return None
    with STATE_LOCK:
        facts = get_memory()
        low = text.lower()
        for f in facts:
            if f["text"].lower() == low or low in f["text"].lower():
                return None  # sudah ada
        fact = {"id": format(int(time.time() * 1000), "x") + str(len(facts)),
                "text": text, "source": source,
                "created": datetime.now().isoformat(timespec="seconds")}
        facts.append(fact)
        save_json(MEMORY_FILE, {"facts": facts[-80:]})
        return fact


# ---------------------------------------------------------------- RAG / BM25
STOPWORDS = set("""
yang dan di ke dari untuk dengan adalah ini itu saya aku kamu dia mereka kami kita
pada dalam tidak ada akan atau juga sudah bisa apa siapa kapan dimana mengapa bagaimana
the a an and or of to in is are was were for on with as by at from this that it be
""".split())


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower())
            if len(t) > 1 and t not in STOPWORDS]


def chunk_text(text, max_chars=750):
    """Pecah dokumen jadi chunk per paragraf (digabung sampai ~750 karakter)."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if len(p) > max_chars:  # paragraf raksasa: pecah per kalimat
            pieces = re.split(r"(?<=[.!?])\s+", p)
        else:
            pieces = [p]
        for piece in pieces:
            if cur and len(cur) + len(piece) + 1 > max_chars:
                chunks.append(cur)
                cur = piece
            else:
                cur = (cur + "\n" + piece) if cur else piece
    if cur:
        chunks.append(cur)
    return chunks


class RagIndex:
    def __init__(self):
        self.docs = []    # [{name, chunks, chars}]
        self.chunks = []  # [{doc, text, tf:{}, len}]
        self.df = Counter()
        self.avgdl = 1.0

    def rebuild(self):
        KNOWLEDGE_DIR.mkdir(exist_ok=True)
        self.docs, self.chunks, self.df = [], [], Counter()
        for p in sorted(KNOWLEDGE_DIR.iterdir()):
            if p.suffix.lower() not in (".md", ".txt") or not p.is_file():
                continue
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            pieces = chunk_text(text)
            self.docs.append({"name": p.name, "chunks": len(pieces),
                              "chars": len(text)})
            for piece in pieces:
                toks = tokenize(piece)
                tf = Counter(toks)
                self.chunks.append({"doc": p.name, "text": piece,
                                    "tf": dict(tf), "len": max(1, len(toks))})
                for t in tf:
                    self.df[t] += 1
        if self.chunks:
            self.avgdl = sum(c["len"] for c in self.chunks) / len(self.chunks)
        with STATE_LOCK:
            save_json(INDEX_FILE, {
                "docs": self.docs, "avgdl": self.avgdl,
                "df": dict(self.df),
                "chunks": self.chunks,
                "built": datetime.now().isoformat(timespec="seconds"),
            })
        return {"documents": len(self.docs), "chunks": len(self.chunks)}

    def search(self, query, k=3):
        """BM25 murni Python. Kembalikan [(skor, chunk)] terbaik, skor > 0."""
        if not self.chunks:
            return []
        q = tokenize(query)
        if not q:
            return []
        n = len(self.chunks)
        k1, b = 1.5, 0.75
        scored = []
        for c in self.chunks:
            score = 0.0
            for t in set(q):
                f = c["tf"].get(t, 0)
                if not f:
                    continue
                idf = math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
                denom = f + k1 * (1 - b + b * c["len"] / self.avgdl)
                score += idf * (f * (k1 + 1)) / denom
            # bonus frasa persis: membantu fakta unik ketemu
            if len(query.strip()) > 12 and query.strip().lower() in c["text"].lower():
                score += 2.0
            if score > 0:
                scored.append((score, c))
        scored.sort(key=lambda x: -x[0])
        # ambang relatif: buang yang jauh lebih lemah dari terbaik
        if scored:
            best = scored[0][0]
            scored = [s for s in scored if s[0] >= max(0.05, best * 0.35)]
        return scored[:k]


RAG = RagIndex()


def safe_doc_name(name):
    name = Path(str(name or "dokumen.md")).name
    name = re.sub(r"[^\w.\- ]", "_", name).strip()
    if not name:
        name = "dokumen.md"
    if Path(name).suffix.lower() not in (".md", ".txt"):
        name += ".md"
    return name[:120]


# ---------------------------------------------------------------- tools
def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _eval_node(node.operand)
        return v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
                      ast.Mod, ast.Pow)):
        a, b = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and (abs(b) > 12 or abs(a) > 1e6):
            raise ValueError("pangkat terlalu besar")
        ops = {ast.Add: lambda: a + b, ast.Sub: lambda: a - b,
               ast.Mult: lambda: a * b, ast.Div: lambda: a / b,
               ast.FloorDiv: lambda: a // b, ast.Mod: lambda: a % b,
               ast.Pow: lambda: a ** b}
        return ops[type(node.op)]()
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in ("sqrt", "abs", "round") and len(node.args) == 1:
        return {"sqrt": math.sqrt, "abs": abs, "round": round}[node.func.id](
            _eval_node(node.args[0]))
    if isinstance(node, ast.Name) and node.id in ("pi", "e"):
        return math.pi if node.id == "pi" else math.e
    raise ValueError("ekspresi tidak didukung")


def try_calculator(text):
    """Deteksi ekspresi matematika di pertanyaan, evaluasi aman via AST."""
    t = text.lower()
    t = t.replace("×", "*").replace("÷", "/").replace("^", "**")
    t = re.sub(r"(\d)\s*x\s*(\d)", r"\1*\2", t)
    t = re.sub(r"(\d)\.(\d{3})\b", r"\1\2", t)          # 1.000 -> 1000
    t = re.sub(r"(\d),(\d)", r"\1.\2", t)               # desimal koma
    m = re.search(r"(?:sqrt|abs|round)?\s*\(?\s*-?\d[\d\s\.\+\-\*/%\(\)\*]*\d\s*\)?",
                  t)
    if not m:
        return None
    expr = m.group(0).strip()
    if not re.search(r"[\+\-\*/%]", expr) and "sqrt" not in expr:
        return None  # cuma angka tunggal, bukan hitungan
    if expr.count("(") != expr.count(")"):
        expr = expr.replace("(", "").replace(")", "")
    try:
        val = _eval_node(ast.parse(expr, mode="eval"))
    except Exception:
        return None
    if isinstance(val, float):
        val = int(val) if val == int(val) and abs(val) < 1e15 else round(val, 6)
    pretty = expr.replace("**", "^").replace("*", " × ").replace("/", " ÷ ")
    return {"tool": "kalkulator", "label": f"Kalkulator: {pretty} = {val}",
            "result": f"{pretty} = {val}"}


HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli",
         "Agustus", "September", "Oktober", "November", "Desember"]


def try_datetime(text):
    t = text.lower()
    if not re.search(r"(jam berapa|tanggal berapa|hari apa|sekarang tanggal|"
                     r"tanggal hari ini|hari ini tanggal|what (time|date|day)|"
                     r"current (time|date))", t):
        return None
    now = datetime.now()
    label = (f"{HARI[now.weekday()]}, {now.day} {BULAN[now.month - 1]} "
             f"{now.year}, pukul {now:%H:%M} waktu lokal")
    return {"tool": "waktu", "label": f"Waktu sekarang: {label}",
            "result": label}


def run_tools(question):
    tools = []
    dt = try_datetime(question)
    if dt:
        tools.append(dt)
    calc = try_calculator(question)
    if calc:
        tools.append(calc)
    return tools


# ---------------------------------------------------------------- memory auto
MEMORY_PATTERNS = [
    (r"(?:nama saya|namaku|nama aku|panggil saya|panggil aku|my name is)\s+"
     r"([A-Za-z][\w' -]{0,40})", "Nama user: {}"),
    (r"(?:saya|aku) (?:suka|gemar|hobi|senang)\s+([^.!?\n]{2,80})",
     "User suka {}"),
    (r"(?:saya|aku) tinggal di\s+([^.!?\n]{2,60})", "User tinggal di {}"),
    (r"(?:saya|aku) (?:berasal )?dari\s+([A-Z][\w' -]{1,40})",
     "User berasal dari {}"),
    (r"(?:pekerjaan saya|profesi saya|saya bekerja sebagai|aku bekerja sebagai)"
     r"\s+([^.!?\n]{2,60})", "Pekerjaan user: {}"),
    (r"(?:makanan favorit(?: saya|ku)?|favorit saya) (?:adalah\s+)?"
     r"([^.!?\n]{2,60})", "Favorit user: {}"),
    (r"(?:tolong )?(?:ingat|catat)(?: ya| dong)?[,:]?\s+(?:bahwa\s+)?"
     r"([^.!?\n]{3,120})", "{}"),
]


def extract_memory(text):
    """Ekstrak fakta sederhana dari pesan user. Kembalikan fakta baru."""
    added = []
    for pat, fmt in MEMORY_PATTERNS:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            val = m.group(1).strip(" ,")
            # potong ekor kalimat yang kepanjangan
            val = re.split(r"\s+(?:dan|tapi|karena|yang)\s+", val)[0].strip()
            if 1 < len(val) <= 120:
                fact = add_fact(fmt.format(val), source="otomatis")
                if fact:
                    added.append(fact)
    return added


# ---------------------------------------------------------------- prompt
def summarize_old(messages):
    """Ringkasan ekstraktif: kalimat pertama tiap pesan lama, dibatasi."""
    lines = []
    for m in messages:
        content = re.sub(r"\s+", " ", str(m.get("content", ""))).strip()
        if not content:
            continue
        first = re.split(r"(?<=[.!?])\s+", content)[0][:160]
        who = "BITNETAssistant" if m.get("role") == "assistant" else "Human"
        lines.append(f"- {who}: {first}")
    summary = "\n".join(lines)
    return summary[:900]


def build_prompt(messages, settings, sources, tools):
    """Prompt satu pesan user sesuai template resmi BitNet.

    llama-cli membungkus -p sebagai "Human: {prompt}\n\nBITNETAssistant:",
    jadi isi prompt cukup: instruksi singkat + konteks + riwayat
    (Human:/BITNETAssistant:) + pertanyaan terakhir. Tanpa label
    "Question:"/"Document:"/"Tool result:" yang gampang dibeo model kecil.
    """
    question = str(messages[-1].get("content", "")) if messages else ""
    head = settings["system_prompt"].strip()
    facts = get_memory()
    if facts:
        head += "\nUser facts: " + "; ".join(
            f["text"] for f in facts[-5:])[:300]
    context = ""
    if sources:
        context = "Context:\n" + "\n\n".join(
            chunk["text"][:700] for _score, chunk in sources)
    budget = int((CTX - settings["max_tokens"] - 300) * 3.4)
    budget -= len(head) + len(context) + len(question)
    turns, total = [], 0
    for m in reversed(messages[:-1]):
        content = str(m.get("content", ""))[:2000]
        total += len(content) + 24
        if total > max(400, budget) and turns:
            break
        turns.append(m)
    turns.reverse()
    dropped = [m for m in messages[:-1] if m not in turns]
    parts = [head]
    if context:
        parts.append(context)
    if dropped:
        parts.append("Earlier:\n" + summarize_old(dropped))
    for m in turns:
        who = "BITNETAssistant" if m.get("role") == "assistant" else "Human"
        parts.append(f"{who}: {str(m.get('content', ''))[:2000]}")
    parts.append("Human: " + question if turns else question)
    return "\n\n".join(parts)


def build_system(settings):
    return settings["system_prompt"]


_PROBE_CACHE = {}


def probe_binary(b):
    """Cek binary benar-benar bisa dieksekusi + flag apa saja yang didukung.
    Hasil di-cache per path+mtime. Kembalikan (ok, detail, help_text)."""
    try:
        key = (b, Path(b).stat().st_mtime)
    except Exception:
        key = (b, 0)
    if key in _PROBE_CACHE:
        return _PROBE_CACHE[key]
    ok, detail, help_text = False, "", ""
    if not os.access(b, os.X_OK):
        detail = f"binary {b} tidak executable (chmod +x)"
    else:
        try:
            r = subprocess.run([b, "--help"], capture_output=True, text=True,
                               timeout=15)
            help_text = (r.stdout or "") + (r.stderr or "")
            ok = r.returncode == 0 and bool(help_text.strip())
            if not ok:
                detail = (f"binary gagal jalan (exit {r.returncode}): "
                          + (help_text.strip()[-300:] or "tanpa output"))
        except Exception as e:
            detail = f"binary gagal dieksekusi: {e}"
    _PROBE_CACHE[key] = (ok, detail, help_text)
    return ok, detail, help_text


def status():
    b, m = binary_path(), model_path()
    base = {"model": "BitNet b1.58 2B4T",
            "knowledge": {"documents": len(RAG.docs), "chunks": len(RAG.chunks)},
            "memory_facts": len(get_memory()),
            "binary": b, "model_file": m,
            "model_size_mb": round(Path(m).stat().st_size / 1e6) if m else None}
    problems = []
    if not b:
        problems.append("binary bitnet.cpp (llama-cli) belum ada — build dulu, lihat README")
    else:
        ok, detail, _ = probe_binary(b)
        if not ok:
            problems.append(detail)
    if not m:
        problems.append("file model .gguf (>500MB) belum ada — download dulu, lihat README")
    elif Path(m).stat().st_size <= 500_000_000:
        problems.append(f"file model {m} cuma {base['model_size_mb']}MB, "
                        "kemungkinan download belum lengkap (harusnya ~1,2GB)")
    if problems:
        return {**base, "ready": False, "detail": "; ".join(problems)}
    return {**base, "ready": True,
            "detail": "Model lokal siap di CPU, tanpa limit kuota."}


LOG_FILE = ROOT / "ayambit.log"


def _log(text):
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"[{datetime.now().isoformat(timespec='seconds')}] {text}\n")
    except Exception:
        pass


def _answer_start(raw, prompt):
    """Awal jawaban di output llama-cli.

    Echo prompt diawali "> " dan diakhiri baris kosong beruntun
    ("\\n\\n\\n") sebelum jawaban. Echo prompt panjang dipotong llama-cli
    dengan "... (truncated)", jadi jangan andalkan echo persis dan
    jangan pakai "\\n\\n" pertama (itu di dalam prompt multi-paragraf,
    bikin konteks prompt terkirim sebagai jawaban).
    """
    m = re.search(r"(?m)^> ", raw)
    if not m:
        return -1
    marker = "> " + prompt
    idx = raw.find(marker)
    if idx >= 0:
        return idx + len(marker)
    trunc = raw.find("... (truncated)", m.start())
    if trunc >= 0:
        sep = raw.find("\n\n", trunc)
        if sep >= 0:
            return sep + 2
    sep = raw.find("\n\n\n", m.start())
    if sep >= 0:
        return sep + 3
    return -1


def _is_looping(text):
    lines = [l.strip() for l in text.splitlines() if len(l.strip()) > 25]
    return len(lines) >= 3 and len(set(lines[-3:])) == 1


def _trim_loop(text):
    seen, out = {}, []
    for line in text.splitlines():
        key = line.strip()
        if len(key) > 25:
            seen[key] = seen.get(key, 0) + 1
            if seen[key] > 2:
                break
        out.append(line)
    return "\n".join(out)


def run_inference(messages, settings, sources, tools, emit):
    b, m = binary_path(), model_path()
    if not b or not m:
        raise RuntimeError(status()["detail"])
    ok, detail, help_text = probe_binary(b)
    if not ok:
        raise RuntimeError(detail)
    prompt = build_prompt(messages, settings, sources, tools)
    # Hanya kirim flag yang benar-benar didukung binary ini (versi bitnet.cpp
    # beda-beda; flag tak dikenal bikin llama-cli langsung exit -> kosong).
    def has(flag):
        return flag in help_text
    # Tanpa -sys: template BitNet mengabaikan peran system; instruksi
    # singkat sudah ada di kepala prompt (lihat build_prompt).
    cmd = [b, "-m", m]
    cmd += ["-p", prompt, "-n", str(settings["max_tokens"]),
            "-c", str(CTX), "-t", THREADS]
    if has("--temp"):
        cmd += ["--temp", str(settings["temperature"])]
    if has("--top-p"):
        cmd += ["--top-p", str(settings["top_p"])]
    if has("--repeat-penalty"):
        cmd += ["--repeat-penalty", "1.2"]
    if has("--repeat-last-n"):
        cmd += ["--repeat-last-n", "256"]
    if has("--reverse-prompt") or has("-r"):
        for rp in ("\nHuman:", "\nYour task", "\nQuestion:",
                   "BITNETAssistant:", "\nContext:"):
            cmd += ["-r", rp]
    for flag in ("--single-turn", "--simple-io", "--log-disable",
                 "--no-display-prompt"):
        if has(flag):
            cmd.append(flag)
    _log("CMD " + " ".join(cmd[:2]) + f" ... prompt {len(prompt)} chars")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, bufsize=1)
    stderr_parts = []

    def drain_stderr():
        try:
            for line in proc.stderr:
                stderr_parts.append(line)
        except Exception:
            pass
    threading.Thread(target=drain_stderr, daemon=True).start()
    raw, emitted, started = "", "", False
    stop_markers = ["\n[ Prompt:", "\nHuman:", "BITNETAssistant:",
                    "\nExiting", "\nQuestion:", "\nDocument:",
                    "\nTool result:", "\n> ", "\nYour task",
                    "Your task is", "\nContext:",
                    "You are AyamBit", "Answer briefly and clearly", "\nHuman:",
                    "\nUser:", "\n## User", "\n## Assistant", "<|assistant|>", "<|user|>"]
    try:
        while True:
            if time.time() - t0 > 600:
                proc.kill()
                raise RuntimeError("inference timeout 600 detik")
            chunk = proc.stdout.read(48)
            if not chunk:
                break
            raw += chunk
            if not started:
                idx = _answer_start(raw, prompt)
                if idx < 0:
                    continue
                started = True
                raw = raw[idx:]
            text = raw
            for sm in stop_markers:
                j = text.find(sm)
                if j >= 0:
                    text = text[:j]
            text = text.lstrip("\n").removeprefix("BITNETAssistant:").lstrip(" :\n")
            # tahan ekor 48 char: stop marker bisa muncul belakangan,
            # yang sudah ter-emit tidak bisa ditarik lagi
            safe = text[:-48] if len(text) > 48 else ""
            if len(safe) > len(emitted):
                emit(safe[len(emitted):])
                emitted = safe
            if _is_looping(text):
                proc.kill()
                raw = text
                break
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
    finally:
        if proc.poll() is None:
            proc.kill()
    # final: potong pengulangan baris, emit sisa yang belum terkirim
    final = _trim_loop(raw.lstrip("\n").removeprefix("BITNETAssistant:").lstrip(" :\n")) if started else ""
    for sm in stop_markers:
        j = final.find(sm)
        if j >= 0:
            final = final[:j]
    final = final.rstrip()
    if len(final) > len(emitted):
        emit(final[len(emitted):])
        emitted = final
    stderr_tail = "".join(stderr_parts).strip()[-800:]
    if stderr_tail:
        _log(f"STDERR exit={proc.returncode}: {stderr_tail}")
    full = emitted.strip()
    if not full:
        # Jangan diam: laporkan error aslinya ke UI + log.
        _log(f"EMPTY exit={proc.returncode} stdout_tail={raw[-500:]!r}")
        raise RuntimeError(
            f"model tidak menghasilkan jawaban (llama-cli exit "
            f"{proc.returncode}). "
            + (f"Error: {stderr_tail}" if stderr_tail else
               f"Output terakhir: {raw.strip()[-300:] or '(kosong)'}")
            + " — detail lengkap di ayambit.log")
    return full, time.time() - t0, max(1, len(full) // 4)


def extractive_answer(question, sources):
    """Jawaban kutipan dokumen: kalimat chunk terbaik yang memuat kata kunci."""
    qwords = set(tokenize(question))
    best = []
    for _score, chunk in sources:
        for sent in re.split(r"(?<=[.!?])\s+", chunk["text"].replace("\n", " ")):
            sent = sent.strip(" #")
            hits = len(qwords & set(tokenize(sent)))
            if hits and len(sent) > 25:
                best.append((hits, sent))
    best.sort(key=lambda x: -x[0])
    picked = []
    for _h, sent in best:
        if sent not in picked:
            picked.append(sent)
        if len(picked) == 2:
            break
    return " ".join(picked)


def answer_grounded(answer, question, sources):
    """Jawaban model dianggap nyambung bila memuat kata kunci konteks."""
    if not sources:
        return True
    keys = set()
    for _s, chunk in sources:
        keys |= set(tokenize(chunk["text"]))
    keys &= set(tokenize(question)) | {"bitnet", "ayambit"}
    if not keys:
        return True
    return bool(keys & set(tokenize(answer)))


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write("[ayambit] " + (fmt % args) + "\n")

    def send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def is_admin(self):
        """Admin lolos bila token env kosong (lokal) atau header cocok."""
        if not ADMIN_TOKEN:
            return True
        given = self.headers.get("X-Admin-Token", "")
        return hmac.compare_digest(given, ADMIN_TOKEN)

    def admin_denied(self, path):
        if path.startswith(ADMIN_PATHS) and not self.is_admin():
            self.send_json({"error": "khusus admin"}, 403)
            return True
        return False

    def read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self):
        path = urlparse(self.path).path
        if self.admin_denied(path):
            return
        if path == "/api/status":
            return self.send_json(status())
        if path == "/api/settings":
            return self.send_json(get_settings())
        if path == "/api/memory":
            return self.send_json({"facts": get_memory()})
        if path == "/api/knowledge":
            return self.send_json({"documents": RAG.docs,
                                   "chunks": len(RAG.chunks)})
        files = {"/": "index.html", "/index.html": "index.html",
                 "/style.css": "style.css", "/app.js": "app.js"}
        name = files.get(path)
        if not name:
            return self.send_json({"error": "tidak ditemukan"}, 404)
        p = ROOT / name
        if not p.is_file():
            return self.send_json({"error": name + " tidak ada"}, 404)
        body = p.read_bytes()
        ctype = {"index.html": "text/html", "style.css": "text/css",
                 "app.js": "application/javascript"}[name]
        self.send_response(200)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        path = urlparse(self.path).path
        if self.admin_denied(path):
            return
        try:
            data = self.read_json()
        except Exception as e:
            return self.send_json({"error": f"request tidak valid: {e}"}, 400)

        if path == "/api/settings":
            cur = get_settings()
            for key in DEFAULT_SETTINGS:
                if key in data:
                    cur[key] = data[key]
            with STATE_LOCK:
                save_json(SETTINGS_FILE, cur)
            return self.send_json(get_settings())

        if path == "/api/memory":
            fact = add_fact(data.get("text", ""), source="manual")
            return self.send_json({"facts": get_memory(), "added": fact})

        if path == "/api/memory/delete":
            with STATE_LOCK:
                facts = [f for f in get_memory() if f["id"] != data.get("id")]
                save_json(MEMORY_FILE, {"facts": facts})
            return self.send_json({"facts": facts})

        if path == "/api/knowledge":
            name = safe_doc_name(data.get("name"))
            content = str(data.get("content", ""))[:500_000]
            if not content.strip():
                return self.send_json({"error": "isi dokumen kosong"}, 400)
            KNOWLEDGE_DIR.mkdir(exist_ok=True)
            (KNOWLEDGE_DIR / name).write_text(content, encoding="utf-8")
            info = RAG.rebuild()
            return self.send_json({"documents": RAG.docs, **info})

        if path == "/api/knowledge/delete":
            name = safe_doc_name(data.get("name"))
            target = KNOWLEDGE_DIR / name
            if target.is_file():
                target.unlink()
            info = RAG.rebuild()
            return self.send_json({"documents": RAG.docs, **info})

        if path == "/api/knowledge/reindex":
            info = RAG.rebuild()
            return self.send_json({"documents": RAG.docs, **info})

        if path != "/api/chat":
            return self.send_json({"error": "tidak ditemukan"}, 404)

        messages = data.get("messages") or []
        if not messages:
            return self.send_json({"error": "messages kosong"}, 400)
        settings = get_settings()
        question = str(messages[-1].get("content", ""))
        new_facts = extract_memory(question)
        sources = RAG.search(question, k=3)
        tools = run_tools(question)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def emit_raw(obj):
            payload = json.dumps(obj, ensure_ascii=False)
            self.wfile.write(f"data: {payload}\n\n".encode())
            self.wfile.flush()

        greeting = re.fullmatch(
            r"(hai|halo|hello|hi|hei|pagi|siang|sore|malam|"
            r"selamat (pagi|siang|sore|malam)|apa kabar)[!. ]*",
            question.strip().lower())
        if greeting and not tools:
            emit_raw({"meta": {"sources": [], "tools": [],
                               "memory_facts": len(get_memory()),
                               "memory_added": [f["text"] for f in new_facts]}})
            emit_raw({"delta": "Halo! Ada yang bisa saya bantu?"})
            emit_raw({"done": True, "seconds": 0.0, "tokens_approx": 0,
                      "tok_per_sec_approx": None})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        # Tool kalkulator/waktu: jawab langsung dari hasil pasti,
        # tanpa menunggu model (model 2B sering mengacaukan angka/tanggal).
        if tools:
            emit_raw({"meta": {
                "sources": [],
                "tools": [{"tool": t["tool"], "label": t["label"]} for t in tools],
                "memory_facts": len(get_memory()),
                "memory_added": [f["text"] for f in new_facts],
            }})
            answers = []
            for t in tools:
                if t["tool"] == "kalkulator":
                    answers.append("Hasilnya " + t["result"].rsplit("=", 1)[-1].strip() + ".")
                else:
                    answers.append("Sekarang " + t["result"] + ".")
            emit_raw({"delta": " ".join(answers)})
            emit_raw({"done": True, "seconds": 0.0, "tokens_approx": 0,
                      "tok_per_sec_approx": None})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        emit_raw({"meta": {
            "sources": [{"doc": c["doc"], "score": round(s, 2),
                         "snippet": c["text"][:280]} for s, c in sources],
            "tools": [{"tool": t["tool"], "label": t["label"]} for t in tools],
            "memory_facts": len(get_memory()),
            "memory_added": [f["text"] for f in new_facts],
        }})

        with LOCK:
            try:
                if sources:
                    # Tahan streaming: model 2B sering ngaco walau konteks
                    # benar; validasi dulu, fallback kutipan dokumen.
                    buf = []
                    full, secs, toks = run_inference(
                        messages, settings, sources, tools, buf.append)
                    if not answer_grounded(full, question, sources):
                        full = extractive_answer(question, sources) or full
                    emit_raw({"delta": full})
                else:
                    full, secs, toks = run_inference(
                        messages, settings, sources, tools,
                        lambda d: emit_raw({"delta": d}))
                emit_raw({"done": True, "seconds": round(secs, 1),
                          "tokens_approx": toks,
                          "tok_per_sec_approx": round(toks / secs, 1) if secs else None})
            except Exception as e:
                emit_raw({"error": str(e)})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()


def self_test():
    """python3 server.py --self-test : cek binary+model, generate 1 jawaban."""
    s = status()
    print(json.dumps(s, ensure_ascii=False, indent=1))
    if not s["ready"]:
        print("SELF-TEST GAGAL:", s["detail"])
        return 1
    out = []
    full, secs, _ = run_inference(
        [{"role": "user", "content": "hai"}],
        get_settings(), [], [], out.append)
    print(f"Jawaban ({secs:.1f}s): {full[:300]}")
    print("SELF-TEST OK" if full.strip() else "SELF-TEST GAGAL: kosong")
    return 0 if full.strip() else 1


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        RAG.rebuild()
        sys.exit(self_test())
    info = RAG.rebuild()
    s = status()
    print(f"AyamBit jalan di http://{HOST}:{PORT}", flush=True)
    print("Status model:", "SIAP" if s["ready"] else "BELUM SIAP — " + s["detail"], flush=True)
    print(f"Knowledge: {info['documents']} dokumen, {info['chunks']} chunk "
          f"| Memory: {len(get_memory())} fakta", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
