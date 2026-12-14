from __future__ import annotations

import os
import shutil
import sys
import threading
import time

from finetune_fit.catalog import CatalogModel, fetch_catalog_from_site
from finetune_fit.downloader import (
    JobManager,
    find_gguf_files_for_model,
    launch_ollama_chat_terminal,
    resolve_ollama_tag,
)
from finetune_fit.hardware import HardwareProfile, detect_hardware, get_default_models_dir
from finetune_fit.scorer import (
    MODEL_TYPES,
    ScoredModel,
    get_short_type_label,
    score_and_filter_catalog,
)
from finetune_fit.web_ui import create_server


def _enable_vt_and_utf8() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if sys.platform == "win32":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            handle = kernel32.GetStdHandle(-11)
            mode = ctypes.c_ulong()
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                kernel32.SetConsoleMode(handle, mode.value | 0x0004)
        except Exception:
            pass


def _read_key() -> str:
    if sys.platform == "win32":
        import msvcrt

        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):
            nxt = msvcrt.getwch()
            return {"H": "UP", "P": "DOWN", "I": "PGUP", "Q": "PGDN"}.get(nxt, "")
        if ch == "\r":
            return "ENTER"
        if ch == "\x1b":
            return "ESC"
        if ch == "\x08":
            return "BACKSPACE"
        return ch
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == "\x1b":
            seq = sys.stdin.read(2)
            return {"[A": "UP", "[B": "DOWN"}.get(seq, "ESC")
        if ch in ("\r", "\n"):
            return "ENTER"
        if ch == "\x7f":
            return "BACKSPACE"
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def run_tui(
    *,
    site_url: str = "https://finetune.tr",
    force_refresh: bool = False,
    models_dir: str | None = None,
) -> int:
    _enable_vt_and_utf8()
    target_dir = get_default_models_dir(models_dir)
    hw: HardwareProfile = detect_hardware(str(target_dir))
    catalog, meta = fetch_catalog_from_site(site_url, force_refresh=force_refresh)
    jobs = JobManager()

    query = ""
    searching = False
    scope = "all"
    model_type = "all"
    only_fits = True
    context_k = 8
    selected = 0
    offset = 0
    status_msg = f"{meta.get('count', len(catalog))} model finetune.tr'den yüklendi. İndirmek için [o] Ollama · [d] GGUF · [w] Görsel Arayüz"

    ctx_options = [4, 8, 16, 32]
    scope_options = ["all", "global", "turkish"]
    scope_labels = {"all": "Tümü", "global": "Global", "turkish": "Türkçe"}
    type_options = ["all"] + [k for k, _, _ in MODEL_TYPES]
    type_labels = {"all": "Tümü", **{k: label for k, label, _ in MODEL_TYPES}}

    while True:
        rows: list[ScoredModel] = score_and_filter_catalog(
            catalog,
            hw,
            query=query,
            scope=scope,
            model_type=model_type,
            only_fits=only_fits,
            context_k=context_k,
        )
        if not rows:
            selected = 0
            offset = 0
        else:
            selected = max(0, min(selected, len(rows) - 1))

        cols, term_rows = shutil.get_terminal_size((110, 28))
        visible_count = max(6, term_rows - 11)
        if selected < offset:
            offset = selected
        elif selected >= offset + visible_count:
            offset = selected - visible_count + 1

        sys.stdout.write("\x1b[2J\x1b[H")
        print("\x1b[1;36mfinetune-fit\x1b[0m · Yerel Donanım Uyumu & İndirici  |  Veri: \x1b[4mfinetune.tr\x1b[0m")
        ollama_txt = f"Hazır ({len(hw.ollama_models)})" if hw.ollama_available else "Yok"
        print(
            f"Donanım: \x1b[1m{hw.gpu_name}\x1b[0m ({hw.vram_gb} GB VRAM / {hw.ram_gb} GB RAM) · "
            f"Disk: {hw.disk_free_gb} GB · Ollama: {ollama_txt}"
        )
        fit_txt = "Açık" if only_fits else "Kapalı"
        print(
            f"Filtre: [{scope_labels[scope]}] · Tür: [{type_labels.get(model_type, model_type)}] · Sığanlar: [{fit_txt}] · Bağlam: [{context_k}K] · "
            f"Ara: \x1b[33m{query or '-'}\x1b[0m{'_' if searching else ''}   ({len(rows)} model)"
        )
        print("-" * min(cols, 130))
        header = f"{'#':>3}  {'Model':<32} {'Tür':<11} {'Boyut':>6} {'Uyum':<9} {'Kuant':<7} {'Mod':<8} {'VRAM':>11} {'Hız':>9} {'Skor':>5}"
        print(f"\x1b[1m{header[:cols]}\x1b[0m")

        for i in range(offset, min(len(rows), offset + visible_count)):
            item = rows[i]
            m: CatalogModel = item.model
            marker = ">" if i == selected else " "
            color = "\x1b[32m" if item.fit_level == "perfect" else ("\x1b[36m" if item.fit_level == "good" else ("\x1b[33m" if item.fit_level == "marginal" else "\x1b[31m"))
            name_str = m.name[:31]
            type_str = get_short_type_label(item.model_type)[:10]
            vram_str = f"{item.required_gb}/{item.total_vram_gb}G"
            tps_str = f"{item.estimated_tps}t/s"
            line = (
                f"{marker}{i+1:>2}  {name_str:<32} {type_str:<11} {m.params_b:>5.1f}B "
                f"{color}{item.fit_label:<9}\x1b[0m {item.quant:<7} {item.run_mode:<8} "
                f"{vram_str:>11} {tps_str:>9} {item.fit_score:>4}"
            )
            if i == selected:
                print(f"\x1b[7m{line}\x1b[0m")
            else:
                print(line)

        if not rows:
            print("\n  (Eşleşen model bulunamadı — [/] ile aramayı temizleyin veya [f] ile tümünü gösterin)")

        print("-" * min(cols, 118))
        active_jobs = jobs.list_jobs()
        if active_jobs:
            top_j = active_jobs[0]
            print(f"\x1b[36mİşlem [{top_j['kind'].upper()}]: {top_j['target_label']} · {top_j['percent']}% · {top_j['message']}\x1b[0m")
        else:
            print(f"\x1b[90mDurum:\x1b[0m {status_msg[:cols - 8]}")
        print("[↑/↓] Seç  [/] Ara  [g] Global/TR  [t] Tür  [f] Sadece Sığanlar  [c] Bağlam  [o] Ollama Çek  [d] GGUF İndir  [r] Çalıştır  [w] Web Arayüz  [q] Çık")
        sys.stdout.flush()

        key = _read_key()
        if searching:
            if key in ("ENTER", "ESC"):
                searching = False
            elif key == "BACKSPACE":
                query = query[:-1]
            elif len(key) == 1 and key.isprintable():
                query += key
            continue

        if key in ("q", "Q"):
            return 0
        if key in ("UP", "k"):
            selected = max(0, selected - 1)
        elif key in ("DOWN", "j"):
            selected = min(max(0, len(rows) - 1), selected + 1)
        elif key == "/":
            searching = True
        elif key in ("g", "G"):
            scope = scope_options[(scope_options.index(scope) + 1) % len(scope_options)]
            selected = 0
        elif key in ("t", "T"):
            model_type = type_options[(type_options.index(model_type) + 1) % len(type_options)]
            selected = 0
        elif key in ("f", "F"):
            only_fits = not only_fits
            selected = 0
        elif key in ("c", "C"):
            context_k = ctx_options[(ctx_options.index(context_k) + 1) % len(ctx_options)]
        elif key in ("w", "W"):
            server, _ = create_server(port=0, site_url=site_url, models_dir=str(target_dir))
            actual_port = server.server_address[1]
            threading.Thread(target=server.serve_forever, daemon=True).start()
            import webbrowser

            webbrowser.open(f"http://127.0.0.1:{actual_port}")
            status_msg = f"Yerel Görsel Web Arayüzü tarayıcıda açıldı: http://127.0.0.1:{actual_port}"
        elif rows and key in ("o", "O"):
            sel = rows[selected]
            tag = resolve_ollama_tag(sel.model.id, sel.quant)
            jobs.start_ollama_pull(sel.model.id, tag)
            status_msg = f"Ollama indirmesi başlatıldı: ollama pull {tag}"
        elif rows and key in ("r", "R"):
            sel = rows[selected]
            tag = resolve_ollama_tag(sel.model.id, sel.quant)
            _, msg = launch_ollama_chat_terminal(tag)
            status_msg = msg
        elif rows and key in ("d", "D"):
            sel = rows[selected]
            status_msg = f"{sel.model.id} için Hugging Face .gguf dosyaları aranıyor..."
            res = find_gguf_files_for_model(sel.model.id, target_quant=sel.quant)
            rec = res.get("recommended")
            if not rec:
                status_msg = f"{sel.model.id} için GGUF bulunamadı. [o] Ollama ile çekebilirsiniz."
            else:
                jobs.start_gguf_download(
                    sel.model.id,
                    rec["repo_id"],
                    rec["filename"],
                    rec["download_url"],
                    target_dir,
                )
                status_msg = f"GGUF indiriliyor: {rec['filename']} ({rec['size_gb']} GB)"
                # Let background progress show smoothly
                time.sleep(0.4)
