from __future__ import annotations

import argparse
import json
import sys

from finetune_fit import __version__
from finetune_fit.catalog import DEFAULT_SITE_URL, fetch_catalog_from_site
from finetune_fit.desktop import run_desktop_app
from finetune_fit.hardware import detect_hardware
from finetune_fit.scorer import get_short_type_label, score_and_filter_catalog
from finetune_fit.tui import run_tui
from finetune_fit.web_ui import run_web_ui


def _configure_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="finetune-fit",
        description="finetune.tr yerel GPU/RAM donanım tarayıcısı + Ollama / GGUF indirici",
    )
    parser.add_argument("--version", action="version", version=f"finetune-fit {__version__}")
    parser.add_argument(
        "--desktop",
        action="store_true",
        help="CMD penceresi olmadan yerel masaüstü penceresinde başlat",
    )
    parser.add_argument(
        "--ui",
        action="store_true",
        help="Tarayıcıda görsel masaüstü/web arayüzünü başlat",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Web arayüzü yerel portu (varsayılan: 8765)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="--ui modunda tarayıcıyı otomatik açma",
    )
    parser.add_argument(
        "--scan",
        action="store_true",
        help="TUI açmadan gerçek donanım özeti ve en uyumlu 20 modeli yazdır",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Donanım + uyumlu model matrisini JSON olarak yazdır",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Önbelleği atlayıp finetune.tr üzerinden kataloğu yeniden indir",
    )
    parser.add_argument(
        "--site",
        default=DEFAULT_SITE_URL,
        help=f"Veri kaynağı URL (varsayılan: {DEFAULT_SITE_URL})",
    )
    parser.add_argument(
        "--models-dir",
        default=None,
        help="GGUF dosyalarının indirileceği yerel klasör",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_stdout()
    args = build_parser().parse_args(argv)

    if args.desktop:
        return run_desktop_app(
            site_url=args.site,
            models_dir=args.models_dir,
            port=args.port if args.port != 8765 else 0,
            no_window=args.no_browser,
        )

    if args.ui:
        return run_web_ui(
            port=args.port,
            site_url=args.site,
            models_dir=args.models_dir,
            open_browser=not args.no_browser,
        )

    if args.scan or args.json:
        hw = detect_hardware(args.models_dir)
        catalog, meta = fetch_catalog_from_site(args.site, force_refresh=args.refresh)
        scored = score_and_filter_catalog(catalog, hw, only_fits=True)
        if args.json:
            payload = {
                "version": __version__,
                "hardware": hw.to_dict(),
                "catalogMeta": meta,
                "fittingCount": len(scored),
                "totalCatalog": len(catalog),
                "topModels": [row.to_dict() for row in scored[:50]],
            }
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0

        print(f"finetune-fit v{__version__} · Veri Kaynağı: {meta.get('source')}")
        print(f"GPU: {hw.gpu_name} | VRAM: {hw.vram_gb} GB | RAM: {hw.ram_gb} GB | Disk Boş: {hw.disk_free_gb} GB")
        print(f"Ollama: {'Kurulu (' + str(len(hw.ollama_models)) + ' model)' if hw.ollama_available else 'Kurulu değil'}")
        print(f"Çalıştırılabilir Model: {len(scored)} / {len(catalog)}\n")
        print(f"{'#':>2}  {'Model':<30} {'Tür':<11} {'Boyut':>6} {'Uyum':<9} {'Kuant':<7} {'Mod':<8} {'VRAM':>11} {'Hız':>9} {'Skor':>4}")
        print("-" * 108)
        for idx, row in enumerate(scored[:20], start=1):
            print(
                f"{idx:>2}  {row.model.name[:29]:<30} {get_short_type_label(row.model_type)[:10]:<11} {row.model.params_b:>5.1f}B "
                f"{row.fit_label:<9} {row.quant:<7} {row.run_mode:<8} "
                f"{row.required_gb:>4.1f}/{row.total_vram_gb:<4.1f}G {row.estimated_tps:>6.1f}t/s {row.fit_score:>4}"
            )
        return 0

    return run_tui(
        site_url=args.site,
        force_refresh=args.refresh,
        models_dir=args.models_dir,
    )
