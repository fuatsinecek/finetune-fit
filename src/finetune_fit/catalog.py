from __future__ import annotations

import json
import re
import time
import urllib.request
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

DEFAULT_SITE_URL = "https://finetune.tr"
CACHE_TTL_SECONDS = 6 * 3600


@dataclass
class CatalogModel:
    id: str
    name: str
    author: str
    params_b: float
    downloads: int
    likes: int
    license: str
    pipeline_tag: str
    is_turkish_native: bool
    benchlm_score: float | None = None
    benchlm_rank: int | None = None
    trbench_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_cache_path() -> Path:
    cache_dir = Path.home() / ".cache" / "finetune-fit"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / "catalog_cache.json"


def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _fetch_json(url: str, timeout: float = 15.0) -> Any:
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "finetune-fit/0.1.0 (+https://finetune.tr)",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw)


def fetch_catalog_from_site(
    site_url: str = DEFAULT_SITE_URL,
    force_refresh: bool = False,
    cache_path: Path | None = None,
) -> tuple[list[CatalogModel], dict[str, Any]]:
    target_cache = cache_path or get_cache_path()
    base = site_url.rstrip("/")

    if not force_refresh and target_cache.exists():
        try:
            cached = json.loads(target_cache.read_text(encoding="utf-8"))
            age = time.time() - float(cached.get("fetched_at", 0))
            raw_items = cached.get("items", [])
            if age < CACHE_TTL_SECONDS and raw_items:
                models = [CatalogModel(**row) for row in raw_items]
                meta = {
                    "source": cached.get("source", base),
                    "from_cache": True,
                    "age_minutes": round(age / 60.0, 1),
                    "count": len(models),
                }
                return models, meta
        except Exception:
            pass

    try:
        llmfit_data = _fetch_json(f"{base}/api/llmfit-catalog")
        items_raw = llmfit_data.get("items") or []

        # Enrich with live BenchLM global scores & TR-Bench scores from finetune.tr
        benchlm_by_norm: dict[str, tuple[float, int]] = {}
        trbench_by_repo: dict[str, float] = {}
        try:
            benchlm_data = _fetch_json(f"{base}/api/benchlm?pageSize=250&sort=rank", timeout=10.0)
            for b in benchlm_data.get("items") or []:
                score = b.get("overallScore")
                rank = b.get("rank")
                if isinstance(score, (int, float)) and isinstance(rank, int):
                    name_key = _norm_key(str(b.get("model", "")))
                    slug_key = _norm_key(str(b.get("slug", "")))
                    if name_key:
                        benchlm_by_norm[name_key] = (float(score), rank)
                    if slug_key:
                        benchlm_by_norm[slug_key] = (float(score), rank)
        except Exception:
            pass

        try:
            lb_data = _fetch_json(f"{base}/api/leaderboard", timeout=10.0)
            for row in lb_data.get("items") or []:
                repo = str(row.get("hfRepo") or "").lower()
                score = row.get("overallScore")
                if repo and isinstance(score, (int, float)):
                    trbench_by_repo[repo] = float(score)
        except Exception:
            pass

        models: list[CatalogModel] = []
        for raw in items_raw:
            model_id = str(raw.get("id") or "")
            name = str(raw.get("name") or model_id)
            if not model_id:
                continue
            params_b = float(raw.get("paramsB") or 7.0)
            n_key = _norm_key(name)
            id_tail_key = _norm_key(model_id.split("/")[-1])
            bl_hit = benchlm_by_norm.get(n_key) or benchlm_by_norm.get(id_tail_key)
            tr_hit = trbench_by_repo.get(model_id.lower())
            models.append(
                CatalogModel(
                    id=model_id,
                    name=name,
                    author=str(raw.get("author") or model_id.split("/")[0]),
                    params_b=params_b,
                    downloads=int(raw.get("downloads") or 0),
                    likes=int(raw.get("likes") or 0),
                    license=str(raw.get("license") or "Açık"),
                    pipeline_tag=str(raw.get("pipelineTag") or "text-generation"),
                    is_turkish_native=bool(raw.get("isTurkishNative")),
                    benchlm_score=round(bl_hit[0], 1) if bl_hit else None,
                    benchlm_rank=bl_hit[1] if bl_hit else None,
                    trbench_score=round(tr_hit, 1) if tr_hit is not None else None,
                )
            )

        payload = {
            "source": base,
            "fetched_at": time.time(),
            "items": [m.to_dict() for m in models],
        }
        target_cache.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return models, {
            "source": base,
            "from_cache": False,
            "age_minutes": 0.0,
            "count": len(models),
        }
    except Exception as exc:
        if target_cache.exists():
            cached = json.loads(target_cache.read_text(encoding="utf-8"))
            models = [CatalogModel(**row) for row in cached.get("items", [])]
            return models, {
                "source": f"{base} (çevrimdışı önbellek)",
                "from_cache": True,
                "error": str(exc),
                "count": len(models),
            }
        raise RuntimeError(f"finetune.tr kataloğuna erişilemedi: {exc}") from exc
