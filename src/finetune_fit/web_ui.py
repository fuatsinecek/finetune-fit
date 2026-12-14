from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from finetune_fit._icon_b64 import FAVICON_PNG_B64, LOGO_PNG_B64
from finetune_fit.catalog import CatalogModel, fetch_catalog_from_site
from finetune_fit.downloader import (
    JobManager,
    find_gguf_files_for_model,
    launch_ollama_chat_terminal,
    resolve_ollama_tag,
)
from finetune_fit.hardware import HardwareProfile, detect_hardware, get_default_models_dir
from finetune_fit.scorer import score_and_filter_catalog


_INDEX_HTML = """<!doctype html>
<html lang="tr">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <link rel="icon" type="image/png" href="/favicon.png" />
  <title>finetune-fit · Yerel Model Uyumu & İndirici</title>
  <style>
    :root {
      --bg: #f8fafc; --card: #ffffff; --border: #e2e8f0; --text: #0f172a;
      --muted: #475569; --blue: #0051c3; --blue-bg: #eff6ff; --green: #047857;
      --green-bg: #ecfdf5; --amber: #b45309; --amber-bg: #fffbeb; --red: #b91c1c; --red-bg: #fef2f2;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); }
    .wrap { max-width: 1240px; margin: 0 auto; padding: 20px 18px 48px; }
    .topbar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 16px; }
    .brand { display: flex; align-items: center; gap: 10px; }
    .badge { font-family: ui-monospace, Consolas, monospace; font-size: 11px; padding: 3px 8px; border-radius: 6px; border: 1px solid var(--border); background: var(--card); color: var(--muted); }
    .btn { display: inline-flex; align-items: center; gap: 6px; border: 1px solid var(--border); background: var(--card); color: var(--text); border-radius: 7px; padding: 6px 11px; font-size: 12px; font-weight: 600; cursor: pointer; text-decoration: none; }
    .btn:hover { border-color: var(--blue); color: var(--blue); }
    .btn-primary { background: var(--blue); border-color: var(--blue); color: #fff; }
    .btn-primary:hover { background: #003d96; color: #fff; }
    .btn-sm { padding: 4px 8px; font-size: 11.5px; }
    .grid4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 16px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
    .kpi-label { font-size: 11.5px; color: var(--muted); font-weight: 500; }
    .kpi-val { font-family: ui-monospace, Consolas, monospace; font-size: 18px; font-weight: 700; margin-top: 4px; }
    .kpi-sub { font-size: 11.5px; color: var(--muted); margin-top: 3px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .toolbar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 12px; }
    .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
    input[type="search"], select { border: 1px solid #cbd5e1; border-radius: 7px; padding: 6px 10px; font-size: 12.5px; background: #fff; color: var(--text); }
    .pill-grp { display: inline-flex; background: #f1f5f9; padding: 2px; border-radius: 7px; border: 1px solid var(--border); }
    .pill { border: none; background: transparent; padding: 5px 10px; font-size: 12px; font-weight: 600; color: var(--muted); border-radius: 5px; cursor: pointer; }
    .pill.active { background: #fff; color: var(--blue); box-shadow: 0 1px 2px rgba(0,0,0,0.06); }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    th { text-align: left; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); background: #f8fafc; padding: 9px 10px; border-bottom: 1px solid var(--border); }
    td { padding: 9px 10px; border-bottom: 1px solid #f1f5f9; vertical-align: middle; }
    tr:hover td { background: #f8fafc; }
    .mono { font-family: ui-monospace, Consolas, monospace; }
    .fit { display: inline-block; padding: 2px 7px; border-radius: 5px; font-size: 11px; font-weight: 600; border: 1px solid; }
    .fit-perfect { background: var(--green-bg); color: var(--green); border-color: #a7f3d0; }
    .fit-good { background: var(--blue-bg); color: var(--blue); border-color: #bfdbfe; }
    .fit-marginal { background: var(--amber-bg); color: var(--amber); border-color: #fde68a; }
    .fit-too_tight { background: var(--red-bg); color: var(--red); border-color: #fecaca; }
    .mtype { display: inline-block; font-family: ui-monospace, Consolas, monospace; font-size: 10.5px; font-weight: 600; padding: 1px 6px; border-radius: 5px; border: 1px solid; margin-left: 4px; }
    .mt-text-to-text { background: #f1f5f9; color: #334155; border-color: #cbd5e1; }
    .mt-image-text-to-text { background: #f5f3ff; color: #6d28d9; border-color: #ddd6fe; }
    .mt-text-to-code { background: #ecfeff; color: #0e7490; border-color: #a5f3fc; }
    .mt-reasoning { background: #fff7ed; color: #c2410c; border-color: #fed7aa; }
    .mt-audio-to-text, .mt-text-to-speech { background: #fdf2f8; color: #be185d; border-color: #fbcfe8; }
    .mt-translation { background: #eff6ff; color: #1d4ed8; border-color: #bfdbfe; }
    .mt-embedding, .mt-any-to-any { background: #ecfdf5; color: #047857; border-color: #a7f3d0; }
    .jobs-box { margin-bottom: 16px; display: none; }
    .job-row { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; padding: 8px 0; border-bottom: 1px solid #f1f5f9; font-size: 12px; }
    .bar-wrap { width: 160px; height: 7px; background: #e2e8f0; border-radius: 99px; overflow: hidden; }
    .bar-fill { height: 100%; background: var(--blue); transition: width 0.3s; }
    dialog { border: 1px solid var(--border); border-radius: 12px; padding: 0; max-width: 660px; width: 92%; box-shadow: 0 20px 50px rgba(15,23,42,0.18); }
    dialog::backdrop { background: rgba(15,23,42,0.45); }
    .dlg-hd { display: flex; align-items: center; justify-content: space-between; padding: 14px 18px; border-bottom: 1px solid var(--border); }
    .dlg-bd { padding: 16px 18px; max-height: 62vh; overflow-y: auto; }
    .file-row { display: flex; align-items: center; justify-content: space-between; gap: 8px; padding: 8px 10px; border: 1px solid var(--border); border-radius: 8px; margin-bottom: 8px; }
  </style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="brand">
      <img src="/logo.png" alt="finetune.tr" style="width:34px;height:34px;object-fit:contain;" />
      <div>
        <div style="font-size:19px;font-weight:700;letter-spacing:-0.02em;">finetune-fit <span class="badge" id="verBadge">v0.1.0</span></div>
        <div style="font-size:12.5px;color:var(--muted);">Gerçek donanım taraması + <a href="https://finetune.tr" target="_blank" style="color:var(--blue);text-decoration:none;font-weight:600;">finetune.tr</a> canlı kataloğu · Ollama &amp; GGUF İndirici</div>
      </div>
    </div>
    <div class="controls">
      <button class="btn" onclick="openFolder()">Klasörü Aç</button>
      <button class="btn" onclick="refreshAll(true)">finetune.tr Yenile</button>
    </div>
  </div>

  <div class="grid4" id="hwGrid">
    <div class="card"><div class="kpi-label">Algılanan GPU</div><div class="kpi-val" id="hwGpu">Taranıyor...</div><div class="kpi-sub" id="hwSrc"></div></div>
    <div class="card"><div class="kpi-label">Bellek (VRAM / RAM)</div><div class="kpi-val" id="hwMem">—</div><div class="kpi-sub" id="hwBw"></div></div>
    <div class="card"><div class="kpi-label">Boş Disk &amp; Hedef</div><div class="kpi-val" id="hwDisk">—</div><div class="kpi-sub" id="hwDir"></div></div>
    <div class="card"><div class="kpi-label">Ollama Motoru</div><div class="kpi-val" id="hwOllama">—</div><div class="kpi-sub" id="hwOllamaSub"></div></div>
  </div>

  <div class="card jobs-box" id="jobsBox">
    <div style="font-size:12.5px;font-weight:700;margin-bottom:6px;">Aktif &amp; Tamamlanan İndirmeler</div>
    <div id="jobsList"></div>
  </div>

  <div class="card" style="padding:0;overflow:hidden;">
    <div class="toolbar" style="padding:12px 14px;border-bottom:1px solid var(--border);margin:0;">
      <div class="controls">
        <input type="search" id="qInput" placeholder="Model, geliştirici veya repo ara..." oninput="debouncedLoadModels()" style="width:240px;" />
        <div class="pill-grp">
          <button class="pill active" data-scope="all" onclick="setScope('all', this)">Tümü</button>
          <button class="pill" data-scope="global" onclick="setScope('global', this)">Global</button>
          <button class="pill" data-scope="turkish" onclick="setScope('turkish', this)">Türkçe</button>
        </div>
        <button class="btn btn-sm" id="fitsBtn" onclick="toggleFits()">Sadece Sığanlar: Açık</button>
      </div>
      <div class="controls">
        <select id="typeSelect" onchange="loadModels()">
          <option value="all">Tüm Türler</option>
          <option value="text-to-text">Text-to-Text</option>
          <option value="image-text-to-text">Image-Text-to-Text</option>
          <option value="text-to-code">Text-to-Code</option>
          <option value="reasoning">Reasoning</option>
          <option value="audio-to-text">Audio-to-Text</option>
          <option value="text-to-speech">Text-to-Speech</option>
          <option value="translation">Translation</option>
          <option value="embedding">Embedding</option>
          <option value="any-to-any">Any-to-Any</option>
        </select>
        <select id="ctxSelect" onchange="loadModels()">
          <option value="4">4K Bağlam</option>
          <option value="8" selected>8K Bağlam</option>
          <option value="16">16K Bağlam</option>
          <option value="32">32K Bağlam</option>
        </select>
        <select id="sortSelect" onchange="loadModels()">
          <option value="fit_score">Uyum Skoru</option>
          <option value="params">Parametre (B)</option>
          <option value="tps">Tahmini Hız</option>
          <option value="downloads">İndirme</option>
        </select>
      </div>
    </div>

    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>#</th><th>Model &amp; Repo</th><th>Uyum</th><th>Kuant.</th><th>Mod</th><th>Gereken VRAM</th><th>Hız</th><th>Skor</th><th style="text-align:right;">İndir &amp; Çalıştır</th>
          </tr>
        </thead>
        <tbody id="tbody">
          <tr><td colspan="9" style="text-align:center;padding:24px;color:var(--muted);">Modeller finetune.tr üzerinden yükleniyor...</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</div>

<dialog id="ggufDialog">
  <div class="dlg-hd">
    <div>
      <div style="font-size:14px;font-weight:700;" id="dlgTitle">GGUF Dosyaları</div>
      <div style="font-size:11.5px;color:var(--muted);" id="dlgSub">Hugging Face deposu taranıyor...</div>
    </div>
    <button class="btn btn-sm" onclick="document.getElementById('ggufDialog').close()">Kapat</button>
  </div>
  <div class="dlg-bd" id="dlgBody"></div>
</dialog>

<script>
let scope = 'all';
let onlyFits = true;
let timer = null;

function setScope(next, btn) {
  scope = next;
  document.querySelectorAll('[data-scope]').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  loadModels();
}

function toggleFits() {
  onlyFits = !onlyFits;
  const btn = document.getElementById('fitsBtn');
  btn.textContent = 'Sadece Sığanlar: ' + (onlyFits ? 'Açık' : 'Kapalı');
  loadModels();
}

function debouncedLoadModels() {
  clearTimeout(timer);
  timer = setTimeout(loadModels, 180);
}

async function loadStatus() {
  const res = await fetch('/api/status');
  const data = await res.json();
  const hw = data.hardware;
  document.getElementById('verBadge').textContent = 'v' + data.version;
  document.getElementById('hwGpu').textContent = hw.gpu_name;
  document.getElementById('hwSrc').textContent = 'Kaynak: ' + hw.detection_source + ' (' + hw.cpu_cores + ' çekirdek)';
  document.getElementById('hwMem').textContent = hw.vram_gb + ' GB VRAM / ' + hw.ram_gb + ' GB RAM';
  document.getElementById('hwBw').textContent = 'Bant genişliği: ~' + hw.bandwidth_gbs + ' GB/s';
  document.getElementById('hwDisk').textContent = hw.disk_free_gb + ' GB Boş';
  document.getElementById('hwDir').textContent = hw.models_dir;
  document.getElementById('hwOllama').textContent = hw.ollama_available ? 'Hazır (' + hw.ollama_models.length + ' model)' : 'Kurulu Değil';
  document.getElementById('hwOllamaSub').textContent = hw.ollama_available ? (hw.ollama_models.slice(0, 3).join(', ') || 'Çekmeye hazır') : 'GGUF doğrudan indirilebilir';
}

async function loadModels(forceRefresh = false) {
  const q = document.getElementById('qInput').value;
  const modelType = document.getElementById('typeSelect').value;
  const ctx = document.getElementById('ctxSelect').value;
  const sort = document.getElementById('sortSelect').value;
  const params = new URLSearchParams({ q, scope, modelType, onlyFits: String(onlyFits), contextK: ctx, sort });
  if (forceRefresh) params.set('refresh', 'true');
  const res = await fetch('/api/models?' + params.toString());
  const data = await res.json();
  const tbody = document.getElementById('tbody');
  if (!data.items || data.items.length === 0) {
    tbody.innerHTML = '<tr><td colspan="9" style="text-align:center;padding:24px;color:var(--muted);">Uygun model bulunamadı. "Sadece Sığanlar" filtresini kapatabilirsiniz.</td></tr>';
    return;
  }
  tbody.innerHTML = data.items.slice(0, 120).map((item, idx) => {
    const scoreBadge = item.benchlm_score ? ' · BenchLM ' + item.benchlm_score : (item.trbench_score ? ' · TR-Bench %' + item.trbench_score : '');
    const runBtn = item.ollama_installed ? `<button class="btn btn-sm btn-primary" onclick="runOllama('${item.ollama_tag}')">Çalıştır</button>` : '';
    const typeClass = 'mt-' + (item.model_type || 'text-to-text');
    const typeBadge = `<span class="mtype ${typeClass}">${esc(item.model_type_label || 'Text-to-Text')}</span>`;
    return `<tr>
      <td class="mono" style="color:var(--muted);">${String(idx + 1).padStart(2, '0')}</td>
      <td>
        <div style="font-weight:600;">${esc(item.name)} <span class="badge">${item.params_b}B</span>${typeBadge}${item.is_turkish_native ? ' <span class="badge" style="color:var(--blue);border-color:#bfdbfe;background:var(--blue-bg);">TR</span>' : ''}</div>
        <div class="mono" style="font-size:11px;color:var(--muted);">${esc(item.id)}${scoreBadge}</div>
      </td>
      <td><span class="fit fit-${item.fit_level}">${esc(item.fit_label)}</span></td>
      <td class="mono" style="font-weight:600;">${esc(item.quant)}</td>
      <td class="mono">${esc(item.run_mode)}</td>
      <td class="mono">
        <div>${item.required_gb} / ${item.total_vram_gb} GB</div>
        <div style="margin-top:4px;width:82px;height:4px;background:#e2e8f0;border-radius:99px;overflow:hidden;"><div style="height:100%;width:${Math.min(100, item.vram_pct || 0)}%;background:${item.fit_level === 'too_tight' ? '#ef4444' : (item.fit_level === 'marginal' ? '#f59e0b' : '#0051c3')};border-radius:99px;"></div></div>
      </td>
      <td class="mono">~${item.estimated_tps} tok/s</td>
      <td class="mono" style="font-weight:700;color:var(--blue);">${item.fit_score}/100</td>
      <td style="text-align:right;white-space:nowrap;">
        ${runBtn}
        <button class="btn btn-sm" onclick="startOllama('${escAttr(item.id)}', '${escAttr(item.ollama_tag)}')">Ollama Çek</button>
        <button class="btn btn-sm btn-primary" onclick="openGguf('${escAttr(item.id)}', '${escAttr(item.quant)}')">GGUF İndir</button>
      </td>
    </tr>`;
  }).join('');
}

function esc(s) { return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }
function escAttr(s) { return String(s).replace(/'/g, "\\'"); }

async function refreshAll(force) {
  await loadStatus();
  await loadModels(force);
}

async function startOllama(modelId, tag) {
  await fetch('/api/download/ollama', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ modelId, tag }) });
  pollJobs();
}

async function runOllama(tag) {
  await fetch('/api/run/ollama', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ tag }) });
}

async function openGguf(modelId, quant) {
  const dlg = document.getElementById('ggufDialog');
  document.getElementById('dlgTitle').textContent = modelId + ' · GGUF Seçici';
  document.getElementById('dlgSub').textContent = 'Hugging Face deposunda ' + quant + ' ve diğer kuantizasyonlar aranıyor...';
  document.getElementById('dlgBody').innerHTML = '<div style="padding:16px;color:var(--muted);">Taranıyor...</div>';
  dlg.showModal();
  const res = await fetch('/api/gguf-files?repo=' + encodeURIComponent(modelId) + '&quant=' + encodeURIComponent(quant));
  const data = await res.json();
  document.getElementById('dlgSub').textContent = 'Çözümlenen depo: ' + data.resolved_repo + ' (' + (data.files ? data.files.length : 0) + ' dosya)';
  if (!data.files || data.files.length === 0) {
    document.getElementById('dlgBody').innerHTML = '<div style="padding:12px;">Doğrudan GGUF dosyası bulunamadı. Ollama üzerinden çekmeyi deneyebilirsiniz.</div>';
    return;
  }
  const recName = data.recommended ? data.recommended.filename : '';
  document.getElementById('dlgBody').innerHTML = data.files.map(f => {
    const isRec = f.filename === recName;
    return `<div class="file-row" style="${isRec ? 'border-color:#0051c3;background:#f8faff;' : ''}">
      <div>
        <div class="mono" style="font-size:12px;font-weight:600;">${esc(f.filename)} ${isRec ? '<span class="badge" style="color:var(--blue);border-color:#bfdbfe;">Önerilen</span>' : ''}</div>
        <div class="mono" style="font-size:11px;color:var(--muted);">${esc(f.quant)} · ${f.size_gb} GB</div>
      </div>
      <button class="btn btn-sm btn-primary" onclick="startGguf('${escAttr(modelId)}','${escAttr(f.repo_id)}','${escAttr(f.filename)}','${escAttr(f.download_url)}')">İndir</button>
    </div>`;
  }).join('');
}

async function startGguf(modelId, repoId, filename, downloadUrl) {
  document.getElementById('ggufDialog').close();
  await fetch('/api/download/gguf', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ modelId, repoId, filename, downloadUrl }) });
  pollJobs();
}

async function openFolder() {
  await fetch('/api/open-folder', { method: 'POST' });
}

async function pollJobs() {
  const res = await fetch('/api/jobs');
  const data = await res.json();
  const box = document.getElementById('jobsBox');
  const list = document.getElementById('jobsList');
  if (!data.jobs || data.jobs.length === 0) { box.style.display = 'none'; return; }
  box.style.display = 'block';
  list.innerHTML = data.jobs.slice(0, 6).map(j => `
    <div class="job-row">
      <div><strong>[${j.kind.toUpperCase()}]</strong> ${esc(j.target_label)} <span class="mono" style="color:var(--muted);">${esc(j.message)}</span></div>
      <div style="display:flex;align-items:center;gap:8px;">
        <div class="bar-wrap"><div class="bar-fill" style="width:${j.percent}%;background:${j.status==='error'?'#ef4444':(j.status==='done'?'#10b981':'#0051c3')};"></div></div>
        <span class="mono" style="width:44px;text-align:right;">${Math.round(j.percent)}%</span>
      </div>
    </div>
  `).join('');
  if (data.jobs.some(j => j.status === 'running')) setTimeout(pollJobs, 900);
  else loadStatus();
}

refreshAll(false);
pollJobs();
</script>
</body>
</html>
"""


class WebUiState:
    def __init__(self, site_url: str, models_dir: str | None) -> None:
        self.site_url = site_url
        self.models_dir = get_default_models_dir(models_dir)
        self.hardware: HardwareProfile = detect_hardware(str(self.models_dir))
        self.catalog: list[CatalogModel] = []
        self.catalog_meta: dict[str, Any] = {}
        self.jobs = JobManager()
        self.last_ping_at: float = time.monotonic()
        self.shutdown_event = threading.Event()

    def ensure_catalog(self, force_refresh: bool = False) -> None:
        if force_refresh or not self.catalog:
            models, meta = fetch_catalog_from_site(self.site_url, force_refresh=force_refresh)
            self.catalog = models
            self.catalog_meta = meta
        if force_refresh:
            self.hardware = detect_hardware(str(self.models_dir))


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    site_url: str = "https://finetune.tr",
    models_dir: str | None = None,
) -> tuple[ThreadingHTTPServer, WebUiState]:
    from finetune_fit import __version__

    state = WebUiState(site_url=site_url, models_dir=models_dir)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: Any, status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8")
            return json.loads(raw)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path == "/" or path == "/index.html":
                raw = _INDEX_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/favicon.png":
                raw = base64.b64decode(FAVICON_PNG_B64)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/logo.png":
                raw = base64.b64decode(LOGO_PNG_B64)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/status":
                state.hardware = detect_hardware(str(state.models_dir))
                self._send_json(
                    {
                        "version": __version__,
                        "hardware": state.hardware.to_dict(),
                        "catalogMeta": state.catalog_meta,
                    }
                )
                return

            if path == "/api/models":
                force = qs.get("refresh", ["false"])[0].lower() == "true"
                try:
                    state.ensure_catalog(force_refresh=force)
                except Exception as exc:
                    self._send_json({"error": str(exc), "items": []}, status=502)
                    return

                q = qs.get("q", [""])[0]
                scope = qs.get("scope", ["all"])[0]
                model_type = qs.get("modelType", ["all"])[0]
                only_fits = qs.get("onlyFits", ["true"])[0].lower() == "true"
                context_k = int(qs.get("contextK", ["8"])[0] or 8)
                quant = qs.get("quant", ["auto"])[0]
                sort_by = qs.get("sort", ["fit_score"])[0]

                scored = score_and_filter_catalog(
                    state.catalog,
                    state.hardware,
                    query=q,
                    scope=scope,
                    model_type=model_type,
                    only_fits=only_fits,
                    context_k=context_k,
                    forced_quant=quant,
                    sort_by=sort_by,
                )
                installed_set = {m.lower() for m in state.hardware.ollama_models}
                items: list[dict[str, Any]] = []
                for row in scored:
                    d = row.to_dict()
                    tag = resolve_ollama_tag(row.model.id, row.quant)
                    d["ollama_tag"] = tag
                    d["ollama_installed"] = tag.lower() in installed_set
                    items.append(d)

                self._send_json({"total": len(items), "items": items})
                return

            if path == "/api/gguf-files":
                repo = qs.get("repo", [""])[0]
                quant = qs.get("quant", ["Q4_K_M"])[0]
                if not repo:
                    self._send_json({"error": "repo gerekli"}, status=400)
                    return
                res = find_gguf_files_for_model(repo, target_quant=quant)
                self._send_json(res)
                return

            if path == "/api/jobs":
                self._send_json({"jobs": state.jobs.list_jobs()})
                return

            self._send_json({"error": "Bulunamadı"}, status=404)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            body = self._read_json_body()

            if path == "/api/download/ollama":
                model_id = str(body.get("modelId") or "")
                tag = str(body.get("tag") or resolve_ollama_tag(model_id))
                job = state.jobs.start_ollama_pull(model_id, tag)
                self._send_json({"ok": True, "job": job.to_dict()})
                return

            if path == "/api/download/gguf":
                model_id = str(body.get("modelId") or "")
                repo_id = str(body.get("repoId") or model_id)
                filename = str(body.get("filename") or "")
                download_url = str(body.get("downloadUrl") or "")
                if not filename or not download_url:
                    self._send_json({"error": "Eksik dosya bilgisi"}, status=400)
                    return
                job = state.jobs.start_gguf_download(
                    model_id, repo_id, filename, download_url, state.models_dir
                )
                self._send_json({"ok": True, "job": job.to_dict()})
                return

            if path == "/api/run/ollama":
                tag = str(body.get("tag") or "")
                if not tag:
                    self._send_json({"error": "tag gerekli"}, status=400)
                    return
                ok, msg = launch_ollama_chat_terminal(tag)
                self._send_json({"ok": ok, "message": msg}, status=200 if ok else 400)
                return

            if path == "/api/open-folder":
                target = str(state.models_dir)
                if sys.platform == "win32":
                    os.startfile(target)  # type: ignore[attr-defined]
                elif sys.platform == "darwin":
                    subprocess.Popen(["open", target])
                else:
                    subprocess.Popen(["xdg-open", target])
                self._send_json({"ok": True, "path": target})
                return

            if path == "/api/ping":
                state.last_ping_at = time.monotonic()
                self._send_json({"ok": True})
                return

            if path == "/api/shutdown":
                state.shutdown_event.set()
                self._send_json({"ok": True})
                return

            self._send_json({"error": "Bulunamadı"}, status=404)

    server = ThreadingHTTPServer((host, port), Handler)
    return server, state


def run_web_ui(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    site_url: str = "https://finetune.tr",
    models_dir: str | None = None,
    open_browser: bool = True,
) -> int:
    server, _ = create_server(host=host, port=port, site_url=site_url, models_dir=models_dir)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    print(f"finetune-fit görsel arayüzü çalışıyor: {url}")
    print("Kapatmak için Ctrl+C tuşlarına basın.")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nSunucu kapatıldı.")
    finally:
        server.server_close()
    return 0
