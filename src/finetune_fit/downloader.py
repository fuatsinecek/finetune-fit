from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


HF_TO_OLLAMA_MAP: dict[str, str] = {
    "meta-llama/llama-3.1-8b-instruct": "llama3.1:8b",
    "meta-llama/llama-3.2-3b-instruct": "llama3.2:3b",
    "meta-llama/llama-3.2-1b-instruct": "llama3.2:1b",
    "meta-llama/llama-3.3-70b-instruct": "llama3.3:70b",
    "meta-llama/llama-4-scout-17b-16e-instruct": "llama4:scout",
    "qwen/qwen2.5-1.5b-instruct": "qwen2.5:1.5b",
    "qwen/qwen2.5-3b-instruct": "qwen2.5:3b",
    "qwen/qwen2.5-7b-instruct": "qwen2.5:7b",
    "qwen/qwen2.5-14b-instruct": "qwen2.5:14b",
    "qwen/qwen2.5-32b-instruct": "qwen2.5:32b",
    "qwen/qwen2.5-72b-instruct": "qwen2.5:72b",
    "qwen/qwen2.5-coder-7b-instruct": "qwen2.5-coder:7b",
    "qwen/qwen2.5-coder-14b-instruct": "qwen2.5-coder:14b",
    "qwen/qwen2.5-coder-32b-instruct": "qwen2.5-coder:32b",
    "qwen/qwen3-4b": "qwen3:4b",
    "qwen/qwen3-8b": "qwen3:8b",
    "qwen/qwen3-14b": "qwen3:14b",
    "qwen/qwen3-32b": "qwen3:32b",
    "qwen/qwen3-30b-a3b": "qwen3:30b-a3b",
    "deepseek-ai/deepseek-r1-distill-qwen-7b": "deepseek-r1:7b",
    "deepseek-ai/deepseek-r1-distill-llama-8b": "deepseek-r1:8b",
    "deepseek-ai/deepseek-r1-distill-qwen-14b": "deepseek-r1:14b",
    "deepseek-ai/deepseek-r1-distill-qwen-32b": "deepseek-r1:32b",
    "deepseek-ai/deepseek-r1-distill-llama-70b": "deepseek-r1:70b",
    "google/gemma-3-4b-it": "gemma3:4b",
    "google/gemma-3-12b-it": "gemma3:12b",
    "google/gemma-3-27b-it": "gemma3:27b",
    "mistralai/mistral-7b-instruct-v0.3": "mistral:7b",
    "mistralai/mistral-nemo-instruct-2407": "mistral-nemo:12b",
    "mistralai/mistral-small-3.1-24b-instruct-2503": "mistral-small3.1:24b",
    "mistralai/codestral-22b-v0.1": "codestral:22b",
    "mistralai/devstral-small-2505": "devstral:24b",
    "mistralai/mixtral-8x7b-instruct-v0.1": "mixtral:8x7b",
    "microsoft/phi-4": "phi4:14b",
    "microsoft/phi-4-mini-instruct": "phi4-mini:3.8b",
    "huggingface/smollm2-1.7b-instruct": "smollm2:1.7b",
    "huggingfacetb/smollm2-1.7b-instruct": "smollm2:1.7b",
    "ibm-granite/granite-3.3-8b-instruct": "granite3.3:8b",
    "openai/gpt-oss-20b": "gpt-oss:20b",
    "openai/gpt-oss-120b": "gpt-oss:120b",
}

_QUANT_TAG_RE = re.compile(
    r"\b(BF16|F16|Q8_0|Q6_K_L|Q6_K|Q5_K_M|Q5_K_S|Q5_0|Q4_K_M|Q4_K_S|IQ4_XS|IQ4_NL|Q3_K_L|Q3_K_M|Q3_K_S|Q2_K)\b",
    re.I,
)


def resolve_ollama_tag(repo_id: str, preferred_quant: str = "Q4_K_M") -> str:
    clean = repo_id.strip()
    mapped = HF_TO_OLLAMA_MAP.get(clean.lower())
    if mapped:
        return mapped
    if "gguf" in clean.lower():
        return f"hf.co/{clean}:{preferred_quant}"
    return f"hf.co/{clean}"


@dataclass(frozen=True)
class GgufFileOption:
    repo_id: str
    filename: str
    size_bytes: int
    size_gb: float
    quant: str
    download_url: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_quant_from_filename(filename: str) -> str:
    m = _QUANT_TAG_RE.search(filename)
    if m:
        return m.group(1).upper()
    m2 = re.search(r"(Q\d(?:_[A-Z0-9]+)+|IQ\d_[A-Z]+|BF16|F16)", filename, re.I)
    return m2.group(1).upper() if m2 else "GGUF"


def _is_split_shard(filename: str) -> bool:
    return bool(re.search(r"-\d{5}-of-\d{5}\.gguf$", filename, re.I))


def select_best_gguf_file(files: list[GgufFileOption], target_quant: str) -> GgufFileOption | None:
    if not files:
        return None
    standalone = [f for f in files if not _is_split_shard(f.filename)]
    pool = standalone if standalone else files
    priority_order = [
        target_quant.upper(),
        "Q4_K_M",
        "Q5_K_M",
        "Q6_K",
        "Q8_0",
        "IQ4_XS",
        "Q3_K_M",
        "BF16",
    ]
    for q in priority_order:
        for f in pool:
            if f.quant.upper() == q:
                return f
        for f in pool:
            if q.split("_")[0] in f.quant.upper():
                return f
    return pool[0]


def _hf_api_get(url: str, timeout: float = 12.0) -> Any:
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "finetune-fit/0.1.0 (+https://finetune.tr)",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _list_repo_gguf_tree(repo_id: str) -> list[GgufFileOption]:
    encoded_repo = urllib.parse.quote(repo_id, safe="/")
    tree = _hf_api_get(f"https://huggingface.co/api/models/{encoded_repo}/tree/main")
    options: list[GgufFileOption] = []
    if not isinstance(tree, list):
        return options
    for entry in tree:
        if entry.get("type") != "file":
            continue
        path = str(entry.get("path") or "")
        lower = path.lower()
        if not lower.endswith(".gguf") or "mmproj" in lower:
            continue
        shard_match = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", lower)
        if shard_match and shard_match.group(1) != "00001":
            continue
        size_bytes = int(entry.get("size") or 0)
        if size_bytes <= 0:
            continue
        encoded_path = urllib.parse.quote(path, safe="/")
        options.append(
            GgufFileOption(
                repo_id=repo_id,
                filename=path,
                size_bytes=size_bytes,
                size_gb=round(size_bytes / (1024.0 ** 3), 2),
                quant=extract_quant_from_filename(path),
                download_url=f"https://huggingface.co/{repo_id}/resolve/main/{encoded_path}?download=true",
            )
        )
    options.sort(key=lambda o: (1 if _is_split_shard(o.filename) else 0, o.size_bytes))
    return options


def find_gguf_files_for_model(repo_id: str, target_quant: str = "Q4_K_M") -> dict[str, Any]:
    # 1. Check the repository directly and <repo_id>-GGUF
    direct_repos = [repo_id]
    if not repo_id.lower().endswith("-gguf"):
        direct_repos.append(f"{repo_id}-GGUF")

    for candidate_repo in direct_repos:
        try:
            direct = _list_repo_gguf_tree(candidate_repo)
        except Exception:
            direct = []
        if direct:
            best = select_best_gguf_file(direct, target_quant)
            return {
                "resolved_repo": candidate_repo,
                "recommended": best.to_dict() if best else None,
                "files": [f.to_dict() for f in direct],
            }

    # 2. If base model is safetensors, look up matching GGUF repos on Hugging Face
    tail = repo_id.split("/")[-1]
    clean_query = re.sub(r"-GGUF$", "", tail, flags=re.I)
    search_url = (
        "https://huggingface.co/api/models?search="
        + urllib.parse.quote(f"{clean_query} gguf")
        + "&sort=downloads&direction=-1&limit=12"
    )
    candidates: list[str] = []
    try:
        hits = _hf_api_get(search_url)
        if isinstance(hits, list):
            for h in hits:
                hid = str(h.get("id") or "")
                if hid and "gguf" in hid.lower():
                    candidates.append(hid)
    except Exception:
        candidates = []

    preferred_authors = ("bartowski/", "unsloth/", "qwen/", "lmstudio-community/", "mradermacher/")
    target_norm = clean_query.lower()

    def _cand_rank(cid: str) -> tuple[int, int]:
        c_tail = cid.split("/")[-1].lower().replace("-gguf", "")
        exact = 0 if c_tail == target_norm else 1
        auth = 0 if any(cid.lower().startswith(p) for p in preferred_authors) else 1
        return (exact, auth)

    candidates.sort(key=_cand_rank)

    for cand in candidates[:6]:
        try:
            files = _list_repo_gguf_tree(cand)
            if files:
                best = select_best_gguf_file(files, target_quant)
                return {
                    "resolved_repo": cand,
                    "recommended": best.to_dict() if best else None,
                    "files": [f.to_dict() for f in files],
                }
        except Exception:
            continue

    return {
        "resolved_repo": repo_id,
        "recommended": None,
        "files": [],
    }


@dataclass
class DownloadJob:
    job_id: str
    kind: str  # "ollama" | "gguf"
    model_id: str
    target_label: str
    status: str  # "running" | "done" | "error"
    percent: float = 0.0
    downloaded_bytes: int = 0
    total_bytes: int = 0
    speed_mbps: float = 0.0
    dest_path: str = ""
    message: str = ""
    started_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class JobManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, DownloadJob] = {}
        self._counter = 0

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                j.to_dict()
                for j in sorted(self._jobs.values(), key=lambda x: x.started_at, reverse=True)
            ]

    def get_job(self, job_id: str) -> DownloadJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def _create_job(self, kind: str, model_id: str, target_label: str, dest_path: str = "") -> DownloadJob:
        with self._lock:
            self._counter += 1
            job_id = f"{kind}-{self._counter}-{int(time.time())}"
            job = DownloadJob(
                job_id=job_id,
                kind=kind,
                model_id=model_id,
                target_label=target_label,
                status="running",
                dest_path=dest_path,
                started_at=time.time(),
                message="Başlatılıyor...",
            )
            self._jobs[job_id] = job
            return job

    def start_ollama_pull(self, model_id: str, tag: str) -> DownloadJob:
        job = self._create_job("ollama", model_id, tag)

        def _worker() -> None:
            ollama = shutil.which("ollama")
            if not ollama:
                with self._lock:
                    job.status = "error"
                    job.message = "Ollama sistemde bulunamadı (https://ollama.com/download)."
                return
            try:
                proc = subprocess.Popen(
                    [ollama, "pull", tag],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0,
                )
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", raw_line).strip()
                    if not line:
                        continue
                    with self._lock:
                        job.message = line[-120:]
                        pct = re.search(r"(\d+(?:\.\d+)?)%", line)
                        if pct:
                            job.percent = min(100.0, float(pct.group(1)))
                code = proc.wait()
                with self._lock:
                    if code == 0:
                        job.status = "done"
                        job.percent = 100.0
                        job.message = f"Ollama ile indirildi: {tag}"
                    else:
                        job.status = "error"
                        job.message = f"Ollama pull çıkış kodu {code}: {job.message}"
            except Exception as exc:
                with self._lock:
                    job.status = "error"
                    job.message = f"Ollama hatası: {exc}"

        threading.Thread(target=_worker, daemon=True).start()
        return job

    def start_gguf_download(
        self,
        model_id: str,
        repo_id: str,
        filename: str,
        download_url: str,
        models_dir: Path,
    ) -> DownloadJob:
        safe_repo = repo_id.replace("/", "__")
        target_dir = models_dir / safe_repo
        target_dir.mkdir(parents=True, exist_ok=True)
        final_path = target_dir / Path(filename).name
        part_path = target_dir / f"{Path(filename).name}.part"
        job = self._create_job("gguf", model_id, filename, dest_path=str(final_path))

        def _worker() -> None:
            try:
                existing_bytes = part_path.stat().st_size if part_path.exists() else 0
                headers = {"User-Agent": "finetune-fit/0.1.0 (+https://finetune.tr)"}
                if existing_bytes > 0:
                    headers["Range"] = f"bytes={existing_bytes}-"
                req = urllib.request.Request(download_url, headers=headers)
                with urllib.request.urlopen(req, timeout=30) as resp:
                    status_code = getattr(resp, "status", 200)
                    content_len = int(resp.headers.get("Content-Length") or 0)
                    if status_code == 206:
                        total_bytes = existing_bytes + content_len
                        mode = "ab"
                        downloaded = existing_bytes
                    else:
                        total_bytes = content_len
                        mode = "wb"
                        downloaded = 0

                    with self._lock:
                        job.total_bytes = total_bytes
                        job.downloaded_bytes = downloaded
                        job.message = "İndiriliyor..."

                    t_last = time.monotonic()
                    bytes_since = 0
                    chunk_size = 512 * 1024
                    with open(part_path, mode) as out_file:
                        while True:
                            chunk = resp.read(chunk_size)
                            if not chunk:
                                break
                            out_file.write(chunk)
                            downloaded += len(chunk)
                            bytes_since += len(chunk)
                            now = time.monotonic()
                            dt = now - t_last
                            if dt >= 0.35:
                                speed_mbps = (bytes_since / (1024.0 * 1024.0)) / dt
                                with self._lock:
                                    job.downloaded_bytes = downloaded
                                    job.speed_mbps = round(speed_mbps, 1)
                                    if total_bytes > 0:
                                        job.percent = round((downloaded / total_bytes) * 100.0, 1)
                                        job.message = (
                                            f"{round(downloaded / (1024**3), 2)} / "
                                            f"{round(total_bytes / (1024**3), 2)} GB "
                                            f"({job.speed_mbps} MB/s)"
                                        )
                                    else:
                                        job.message = f"{round(downloaded / (1024**2), 1)} MB ({job.speed_mbps} MB/s)"
                                t_last = now
                                bytes_since = 0

                part_path.replace(final_path)
                with self._lock:
                    job.status = "done"
                    job.percent = 100.0
                    job.downloaded_bytes = final_path.stat().st_size
                    job.message = f"Tamamlandı: {final_path}"
            except Exception as exc:
                with self._lock:
                    job.status = "error"
                    job.message = f"GGUF indirme hatası: {exc}"

        threading.Thread(target=_worker, daemon=True).start()
        return job


def launch_ollama_chat_terminal(tag: str) -> tuple[bool, str]:
    ollama = shutil.which("ollama")
    if not ollama:
        return False, "Ollama sistemde kurulu değil."
    try:
        if sys.platform == "win32":
            subprocess.Popen(
                ["cmd.exe", "/c", "start", f"finetune-fit :: {tag}", ollama, "run", tag],
                creationflags=subprocess.CREATE_NEW_CONSOLE,
            )
            return True, f"Yeni terminal penceresinde başlatıldı: ollama run {tag}"
        if sys.platform == "darwin":
            subprocess.Popen(["osascript", "-e", f'tell application "Terminal" to do script "ollama run {tag}"'])
            return True, f"Terminal başlatıldı: ollama run {tag}"
        subprocess.Popen([ollama, "run", tag])
        return True, f"Başlatıldı: ollama run {tag}"
    except Exception as exc:
        return False, f"Terminal başlatılamadı: {exc}"
