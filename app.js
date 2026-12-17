"use strict";
const $ = (s) => document.querySelector(s);
const chatListEl = $("#chatList"), messagesEl = $("#messages"), welcomeEl = $("#welcome");
const inputEl = $("#input"), sendBtn = $("#sendBtn"), badgeEl = $("#modelBadge"), dotEl = $("#statusDot");

let chats = JSON.parse(localStorage.getItem("ayambit_chats") || "[]");
let activeId = localStorage.getItem("ayambit_active") || null;
let busy = false;

function save() {
  localStorage.setItem("ayambit_chats", JSON.stringify(chats));
  localStorage.setItem("ayambit_active", activeId || "");
}
function activeChat() { return chats.find(c => c.id === activeId) || null; }
function newChat() {
  const c = { id: Date.now().toString(36), title: "Chat baru", messages: [] };
  chats.unshift(c); activeId = c.id; save(); render();
  inputEl.focus();
}
function esc(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}
// Markdown sederhana: blok kode, inline code, bold, heading, list, paragraf
function md(text) {
  const blocks = [];
  text = text.replace(/```(\w*)\n?([\s\S]*?)(```|$)/g, (m, lang, code) => {
    blocks.push("<pre><code>" + esc(code.replace(/\n$/, "")) + "</code></pre>");
    return "\u0000" + (blocks.length - 1) + "\u0000";
  });
  const lines = esc(text).split("\n");
  let html = "", inUl = false, inOl = false;
  const inline = (s) => s
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|\W)\*([^*]+)\*/g, "$1<em>$2</em>");
  for (const line of lines) {
    const ph = line.trim().match(/^\u0000(\d+)\u0000$/);
    if (ph) { if (inUl) { html += "</ul>"; inUl = false; } if (inOl) { html += "</ol>"; inOl = false; } html += blocks[+ph[1]]; continue; }
    const h = line.match(/^(#{1,3})\s+(.*)/);
    const ul = line.match(/^\s*[-*]\s+(.*)/);
    const ol = line.match(/^\s*\d+[.)]\s+(.*)/);
    if (h) { if (inUl) { html += "</ul>"; inUl = false; } if (inOl) { html += "</ol>"; inOl = false; } html += "<h3>" + inline(h[2]) + "</h3>"; }
    else if (ul) { if (inOl) { html += "</ol>"; inOl = false; } if (!inUl) { html += "<ul>"; inUl = true; } html += "<li>" + inline(ul[1]) + "</li>"; }
    else if (ol) { if (inUl) { html += "</ul>"; inUl = false; } if (!inOl) { html += "<ol>"; inOl = true; } html += "<li>" + inline(ol[1]) + "</li>"; }
    else {
      if (inUl) { html += "</ul>"; inUl = false; }
      if (inOl) { html += "</ol>"; inOl = false; }
      if (line.trim()) html += "<p>" + inline(line) + "</p>";
    }
  }
  if (inUl) html += "</ul>";
  if (inOl) html += "</ol>";
  return html;
}
// Chip meta: sumber RAG, tool yang dipakai, memory baru
function metaHtml(meta) {
  if (!meta) return "";
  let html = "";
  if (meta.tools && meta.tools.length)
    html += meta.tools.map(t => '<span class="chip chip-tool">' + esc(t.label.replace(/^[\u{1F000}-\u{1FAFF}\u2600-\u27BF\uFE0F\s]+/u, '')) + "</span>").join("");
  if (meta.sources && meta.sources.length) {
    const names = [...new Set(meta.sources.map(s => s.doc))];
    html += '<button class="chip chip-src" type="button">Sumber · Memakai ' + meta.sources.length +
      " sumber: " + esc(names.join(", ")) + "</button>";
    html += '<div class="src-detail" hidden>' + meta.sources.map(s =>
      '<div class="src-item"><strong>' + esc(s.doc) + "</strong> (skor " + s.score + ")<br>" +
      esc(s.snippet) + "…</div>").join("") + "</div>";
  }
  if (meta.memory_added && meta.memory_added.length)
    html += '<span class="chip chip-mem">Diingat: ' + esc(meta.memory_added.join("; ")) + "</span>";
  return html ? '<div class="meta-row">' + html + "</div>" : "";
}
function bindMeta(container) {
  container.querySelectorAll(".chip-src").forEach(btn => {
    btn.onclick = () => {
      const detail = btn.parentElement.querySelector(".src-detail");
      if (detail) detail.hidden = !detail.hidden;
    };
  });
}
function renderList() {
  chatListEl.innerHTML = "";
  for (const c of chats) {
    const d = document.createElement("div");
    d.className = "chat-item" + (c.id === activeId ? " active" : "");
    d.innerHTML = '<span class="t"></span><button class="del" title="Hapus chat"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M6 6l12 12M18 6L6 18"/></svg></button>';
    d.querySelector(".t").textContent = c.title;
    d.onclick = () => { activeId = c.id; save(); render(); closeSidebar(); };
    d.querySelector(".del").onclick = (e) => {
      e.stopPropagation();
      chats = chats.filter(x => x.id !== c.id);
      if (activeId === c.id) activeId = chats.length ? chats[0].id : null;
      save(); render();
    };
    chatListEl.appendChild(d);
  }
}
function bubble(role, html) {
  const d = document.createElement("div");
  d.className = "msg " + role;
  const mark = '<svg viewBox="0 0 64 64" fill="none" aria-hidden="true"><circle cx="30" cy="35" r="18" fill="#f5b921"/><path d="M44 34l11 4.5L44 43z" fill="#e07b24"/><circle cx="36" cy="30" r="3.2" fill="#1c1c1a"/><path d="M24 19c.8-5.4 5.6-8 9.4-6-3 .9-4.4 3.2-4.4 6.4z" fill="#f5b921"/></svg>';
  d.innerHTML = '<div class="who">' + (role === "user" ? "Kamu" : mark + "AyamBit") +
    '</div><div class="bubble"></div>';
  d.querySelector(".bubble").innerHTML = html;
  messagesEl.appendChild(d);
  bindMeta(d);
  scrollDown();
  return d.querySelector(".bubble");
}
function scrollDown() { const a = $("#chatArea"); a.scrollTop = a.scrollHeight; }
function render() {
  renderList();
  const c = activeChat();
  messagesEl.innerHTML = "";
  const has = c && c.messages.length;
  welcomeEl.style.display = has ? "none" : "block";
  if (has) for (const m of c.messages)
    bubble(m.role, m.role === "user"
      ? "<p>" + esc(m.content).replace(/\n/g, "<br>") + "</p>"
      : metaHtml(m.meta) + md(m.content));
}
async function checkStatus() {
  try {
    const r = await fetch("/api/status");
    const s = await r.json();
    if (s.ready) {
      badgeEl.textContent = "Model siap";
      badgeEl.className = "badge ok";
      dotEl.className = "dot dot-ok";
    } else {
      badgeEl.textContent = "Model belum siap";
      badgeEl.className = "badge err";
      dotEl.className = "dot dot-err";
      badgeEl.title = s.detail || "";
    }
  } catch (e) {
    badgeEl.textContent = "Tidak terhubung";
    badgeEl.className = "badge err";
    dotEl.className = "dot dot-err";
  }
}
async function send(text) {
  text = (text || "").trim();
  if (!text || busy) return;
  if (!activeChat()) newChat();
  const c = activeChat();
  c.messages.push({ role: "user", content: text });
  if (c.messages.length === 1) c.title = text.slice(0, 42);
  save(); render();
  inputEl.value = ""; autoGrow();
  busy = true; sendBtn.disabled = true;
  const bub = bubble("assistant", '<span class="typing"><i></i><i></i><i></i></span>');
  let full = "", meta = null;
  try {
    const r = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages: c.messages.map(m => ({ role: m.role, content: m.content })) })
    });
    if (!r.ok || !r.body) throw new Error("Server error " + r.status);
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) >= 0) {
        const line = buf.slice(0, idx).trim();
        buf = buf.slice(idx + 2);
        if (!line.startsWith("data:")) continue;
        const data = line.slice(5).trim();
        if (data === "[DONE]") continue;
        try {
          const j = JSON.parse(data);
          if (j.error) throw new Error(j.error);
          if (j.meta) {
            meta = j.meta;
            bub.innerHTML = metaHtml(meta) + '<span class="typing"><i></i><i></i><i></i></span>';
            bindMeta(bub);
          }
          if (j.delta) {
            full += j.delta;
            bub.innerHTML = metaHtml(meta) + md(full) + '<span class="cursor"></span>';
            bindMeta(bub);
            scrollDown();
          }
        } catch (e) { if (e.message && !e.message.startsWith("Unexpected")) throw e; }
      }
    }
    if (!full) full = "(model tidak menghasilkan jawaban — cek ayambit.log di server)";
    bub.innerHTML = metaHtml(meta) + md(full);
    bindMeta(bub);
  } catch (e) {
    full = "Error: " + e.message;
    bub.innerHTML = metaHtml(meta) + md(full);
    bindMeta(bub);
  }
  c.messages.push({ role: "assistant", content: full, meta: meta });
  save(); renderList();
  busy = false; sendBtn.disabled = false;
  inputEl.focus();
}
function autoGrow() {
  inputEl.style.height = "auto";
  inputEl.style.height = Math.min(inputEl.scrollHeight, 180) + "px";
}
sendBtn.onclick = () => send(inputEl.value);
inputEl.addEventListener("input", autoGrow);
inputEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(inputEl.value); }
});
$("#newChatBtn").onclick = () => { newChat(); closeSidebar(); };
document.querySelectorAll(".sugg").forEach(b => b.onclick = () => send(b.dataset.prompt || b.textContent));
const sidebar = $("#sidebar"), overlay = $("#overlay");
function closeSidebar() { sidebar.classList.remove("open"); overlay.classList.remove("show"); }
$("#menuBtn").onclick = () => { sidebar.classList.add("open"); overlay.classList.add("show"); };
overlay.onclick = closeSidebar;

/* ---------------- Mode admin (?admin=1) ----------------
   Panel Knowledge/Memory/Pengaturan hanya untuk admin: tidak tampil
   untuk user biasa. Bila server memasang AYAMBIT_ADMIN_TOKEN, token
   diminta sekali lalu dikirim sebagai header X-Admin-Token. */
const ADMIN = new URLSearchParams(location.search).get("admin") === "1";
if (ADMIN) document.querySelectorAll(".admin-only").forEach(el => el.hidden = false);
const panel = $("#panel"), panelOverlay = $("#panelOverlay");
async function api(path, body, retry) {
  const headers = { "Content-Type": "application/json" };
  const token = sessionStorage.getItem("ayambit_admin_token");
  if (token) headers["X-Admin-Token"] = token;
  const r = await fetch(path, body === undefined
    ? { headers }
    : { method: "POST", headers, body: JSON.stringify(body) });
  const j = await r.json();
  if (r.status === 403 && !retry) {
    const entered = prompt("Token admin:");
    if (entered) {
      sessionStorage.setItem("ayambit_admin_token", entered);
      return api(path, body, true);
    }
  }
  if (!r.ok) throw new Error(j.error || ("Server error " + r.status));
  return j;
}
function openPanel(tab) {
  if (!ADMIN) return;
  panel.classList.add("open");
  panelOverlay.classList.add("show");
  document.querySelectorAll(".ptab").forEach(b =>
    b.classList.toggle("active", b.dataset.tab === tab));
  document.querySelectorAll(".ptab-body").forEach(s =>
    s.style.display = s.id === "tab-" + tab ? "block" : "none");
  if (tab === "knowledge") loadDocs();
  if (tab === "memory") loadFacts();
  if (tab === "settings") loadSettings();
}
function closePanel() {
  panel.classList.remove("open");
  panelOverlay.classList.remove("show");
}
document.querySelectorAll(".panel-btn, .ptab").forEach(b =>
  b.onclick = () => openPanel(b.dataset.tab));
$("#panelClose").onclick = closePanel;
panelOverlay.onclick = closePanel;

/* Knowledge */
async function loadDocs() {
  const list = $("#docList");
  try {
    const j = await api("/api/knowledge");
    if (!j.documents.length) {
      list.innerHTML = '<p class="empty-note">Belum ada dokumen.</p>';
      return;
    }
    list.innerHTML = "";
    for (const d of j.documents) {
      const row = document.createElement("div");
      row.className = "item-row";
      row.innerHTML = '<span class="item-t"><strong></strong><small></small></span>' +
        '<button class="del" title="Hapus dokumen"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M6 6l12 12M18 6L6 18"/></svg></button>';
      row.querySelector("strong").textContent = d.name;
      row.querySelector("small").textContent = d.chunks + " chunk · " + d.chars + " karakter";
      row.querySelector(".del").onclick = async () => {
        await api("/api/knowledge/delete", { name: d.name });
        $("#docStatus").textContent = "Dokumen dihapus.";
        loadDocs();
      };
      list.appendChild(row);
    }
  } catch (e) { list.innerHTML = '<p class="empty-note">Error: ' + esc(e.message) + "</p>"; }
}
$("#docAddBtn").onclick = async () => {
  const name = $("#docName").value.trim() || "dokumen.md";
  const content = $("#docContent").value;
  try {
    const j = await api("/api/knowledge", { name, content });
    $("#docStatus").textContent = "Tersimpan (" + j.chunks + " chunk).";
    $("#docName").value = ""; $("#docContent").value = "";
    loadDocs();
  } catch (e) { $("#docStatus").textContent = "Error: " + e.message; }
};
$("#docFile").onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    const content = await file.text();
    const j = await api("/api/knowledge", { name: file.name, content });
    $("#docStatus").textContent = file.name + " tersimpan (" + j.chunks + " chunk).";
    loadDocs();
  } catch (err) { $("#docStatus").textContent = "Error: " + err.message; }
  e.target.value = "";
};
$("#reindexBtn").onclick = async () => {
  try {
    const j = await api("/api/knowledge/reindex", {});
    $("#docStatus").textContent = "Indeks diperbarui (" + j.chunks + " chunk).";
    loadDocs();
  } catch (e) { $("#docStatus").textContent = "Error: " + e.message; }
};

/* Memory */
async function loadFacts() {
  const list = $("#factList");
  try {
    const j = await api("/api/memory");
    if (!j.facts.length) {
      list.innerHTML = '<p class="empty-note">Belum ada fakta tersimpan.</p>';
      return;
    }
    list.innerHTML = "";
    for (const f of j.facts) {
      const row = document.createElement("div");
      row.className = "item-row";
      row.innerHTML = '<span class="item-t"><span></span><small></small></span>' +
        '<button class="del" title="Hapus fakta"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M6 6l12 12M18 6L6 18"/></svg></button>';
      row.querySelector(".item-t span").textContent = f.text;
      row.querySelector("small").textContent = "Sumber: " + (f.source || "manual");
      row.querySelector(".del").onclick = async () => {
        await api("/api/memory/delete", { id: f.id });
        loadFacts();
      };
      list.appendChild(row);
    }
  } catch (e) { list.innerHTML = '<p class="empty-note">Error: ' + esc(e.message) + "</p>"; }
}
$("#factAddBtn").onclick = async () => {
  const text = $("#factInput").value.trim();
  if (!text) return;
  try {
    await api("/api/memory", { text });
    $("#factInput").value = "";
    $("#factStatus").textContent = "Tersimpan.";
    loadFacts();
  } catch (e) { $("#factStatus").textContent = "Error: " + e.message; }
};

/* Pengaturan */
const DEFAULT_SYSTEM = "You are AyamBit Pro, an advanced and careful AI assistant running locally on the user's computer. Think step by step, then show only the final answer. Put the main point first, then brief detail, using clean markdown and concrete examples. For simple facts, answer directly and briefly. For complex questions, answer thoroughly. For coding, give complete working code plus a short explanation. If you are unsure, say so honestly and never invent facts. If document context or tool results are given, answer from them, trust their numbers, and name the source. Use the known facts about the user naturally. Always reply in the user's language.";
function syncSettingLabels() {
  $("#tempVal").textContent = "= " + $("#setTemp").value;
  $("#maxVal").textContent = "= " + $("#setMax").value;
  $("#toppVal").textContent = "= " + $("#setTopp").value;
}
["setTemp", "setMax", "setTopp"].forEach(id =>
  $("#" + id).addEventListener("input", syncSettingLabels));
async function loadSettings() {
  try {
    const s = await api("/api/settings");
    $("#setSystem").value = s.system_prompt;
    $("#setTemp").value = s.temperature;
    $("#setMax").value = s.max_tokens;
    $("#setTopp").value = s.top_p;
    syncSettingLabels();
  } catch (e) { $("#setStatus").textContent = "Error: " + e.message; }
}
$("#setSaveBtn").onclick = async () => {
  try {
    await api("/api/settings", {
      system_prompt: $("#setSystem").value,
      temperature: parseFloat($("#setTemp").value),
      max_tokens: parseInt($("#setMax").value, 10),
      top_p: parseFloat($("#setTopp").value)
    });
    $("#setStatus").textContent = "Tersimpan.";
  } catch (e) { $("#setStatus").textContent = "Error: " + e.message; }
};
$("#setResetBtn").onclick = () => {
  $("#setSystem").value = DEFAULT_SYSTEM;
  $("#setTemp").value = 0.6; $("#setMax").value = 256; $("#setTopp").value = 0.9;
  syncSettingLabels();
  $("#setStatus").textContent = "Default dimuat, klik Simpan.";
};

document.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
    e.preventDefault(); newChat(); closeSidebar();
  }
  if (e.key === "Escape") { closePanel(); closeSidebar(); }
});

if (!chats.length) newChat(); else render();
checkStatus();
setInterval(checkStatus, 15000);
