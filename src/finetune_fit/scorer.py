from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any

from finetune_fit.catalog import CatalogModel
from finetune_fit.hardware import HardwareProfile


@dataclass(frozen=True)
class QuantSpec:
    id: str
    bytes_per_param: float
    quality_multiplier: float


QUANT_SPECS: tuple[QuantSpec, ...] = (
    QuantSpec("BF16", 2.00, 1.00),
    QuantSpec("Q8_0", 1.07, 0.99),
    QuantSpec("Q6_K", 0.82, 0.97),
    QuantSpec("Q5_K_M", 0.70, 0.95),
    QuantSpec("Q4_K_M", 0.58, 0.92),
    QuantSpec("IQ4_XS", 0.53, 0.90),
    QuantSpec("Q3_K_M", 0.45, 0.84),
    QuantSpec("Q2_K", 0.35, 0.74),
)

FIT_LABELS: dict[str, str] = {
    "perfect": "Mükemmel",
    "good": "Sorunsuz",
    "marginal": "Sınırda",
    "too_tight": "Sığmıyor",
}

MODEL_TYPES: tuple[tuple[str, str, str], ...] = (
    ("text-to-text", "Text-to-Text", "Text-to-Text"),
    ("image-text-to-text", "Image-Text-to-Text", "Image-Text"),
    ("text-to-code", "Text-to-Code", "Text-to-Code"),
    ("reasoning", "Reasoning", "Reasoning"),
    ("audio-to-text", "Audio-to-Text", "Audio-Text"),
    ("text-to-speech", "Text-to-Speech", "TTS"),
    ("translation", "Translation", "Translation"),
    ("embedding", "Embedding", "Embedding"),
    ("any-to-any", "Any-to-Any", "Any-to-Any"),
)

_SHORT_TYPE_LABELS = {k: short for k, _, short in MODEL_TYPES}


def classify_model_type(model: CatalogModel) -> tuple[str, str]:
    tag = (model.pipeline_tag or "").strip().lower()
    text = f"{model.id} {model.name}".lower()

    if tag == "any-to-any":
        return "any-to-any", "Any-to-Any"
    if tag == "image-text-to-text" or "-vl-" in text or "vision" in text or "gemma-3" in text or "gemma 3" in text or "llama-4-scout" in text:
        return "image-text-to-text", "Image-Text-to-Text"
    if tag == "automatic-speech-recognition" or "whisper" in text:
        return "audio-to-text", "Audio-to-Text"
    if tag == "text-to-speech":
        return "text-to-speech", "Text-to-Speech"
    if tag == "translation":
        return "translation", "Translation"
    if tag in ("feature-extraction", "sentence-similarity") or "embed" in text or "bge-" in text:
        return "embedding", "Embedding"
    if any(k in text for k in ("coder", "codestral", "devstral", "starcoder", "code-")):
        return "text-to-code", "Text-to-Code"
    if any(k in text for k in ("-r1", " r1 ", "qwq", "reasoning")):
        return "reasoning", "Reasoning"
    return "text-to-text", "Text-to-Text"


def get_short_type_label(type_key: str) -> str:
    return _SHORT_TYPE_LABELS.get(type_key, "Text-to-Text")


@dataclass(frozen=True)
class ScoredModel:
    model: CatalogModel
    model_type: str
    model_type_label: str
    quant: str
    fit_level: str
    fit_label: str
    run_mode: str
    weights_gb: float
    kv_cache_gb: float
    required_gb: float
    total_vram_gb: float
    vram_pct: int
    estimated_tps: float
    fit_score: int

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.model.to_dict(),
            "model_type": self.model_type,
            "model_type_label": self.model_type_label,
            "quant": self.quant,
            "fit_level": self.fit_level,
            "fit_label": self.fit_label,
            "run_mode": self.run_mode,
            "weights_gb": self.weights_gb,
            "kv_cache_gb": self.kv_cache_gb,
            "required_gb": self.required_gb,
            "total_vram_gb": self.total_vram_gb,
            "vram_pct": self.vram_pct,
            "estimated_tps": self.estimated_tps,
            "fit_score": self.fit_score,
        }


def _round1(val: float) -> float:
    return round(val * 10.0) / 10.0


def evaluate_model_fit(
    model: CatalogModel,
    hw: HardwareProfile,
    *,
    context_k: int = 8,
    forced_quant: str = "auto",
) -> ScoredModel:
    safe_params = max(0.1, float(model.params_b))
    total_vram = _round1(max(0.0, float(hw.vram_gb)))
    unified_budget = total_vram * (0.78 if hw.unified else 0.94)
    kv_cache_gb = _round1(max(0.2, 0.00016 * safe_params * context_k * 1024 * 0.25))
    overhead_gb = 0.6

    def calc_for(spec: QuantSpec) -> tuple[float, float]:
        w_gb = _round1(safe_params * spec.bytes_per_param)
        req_gb = _round1(w_gb + kv_cache_gb + overhead_gb)
        return w_gb, req_gb

    chosen = QUANT_SPECS[4]  # Q4_K_M default fallback
    if forced_quant != "auto":
        for q in QUANT_SPECS:
            if q.id.lower() == forced_quant.lower():
                chosen = q
                break
    else:
        found = False
        for q in QUANT_SPECS:
            _, req_gb = calc_for(q)
            if unified_budget > 0 and req_gb <= unified_budget:
                chosen = q
                found = True
                break
        if not found:
            chosen = QUANT_SPECS[4]

    weights_gb, required_gb = calc_for(chosen)
    ratio = required_gb / total_vram if total_vram > 0 else 99.0

    run_mode = "Birleşik" if hw.unified else "GPU"
    if unified_budget > 0 and required_gb <= unified_budget:
        fit_level = "perfect" if ratio <= 0.72 else "good"
    elif not hw.unified and required_gb <= total_vram + hw.ram_gb * 0.75:
        vram_share = total_vram / max(0.1, required_gb)
        if vram_share >= 0.45 and total_vram > 0:
            run_mode = "GPU+RAM"
            fit_level = "marginal"
        elif required_gb <= hw.ram_gb * 0.8:
            run_mode = "CPU"
            fit_level = "marginal"
        else:
            run_mode = "CPU"
            fit_level = "too_tight"
    elif hw.unified and required_gb <= max(total_vram * 0.95, hw.ram_gb * 0.75):
        run_mode = "Birleşik" if required_gb <= total_vram else "CPU"
        fit_level = "marginal"
    else:
        run_mode = "Birleşik" if hw.unified else "CPU"
        fit_level = "too_tight"

    gpu_count = max(1, hw.gpu_count)
    agg_bw = hw.bandwidth_gbs * (1.0 + (gpu_count - 1) * 0.75 if gpu_count > 1 else 1.0)
    raw_tps = (agg_bw / max(0.4, weights_gb)) * 0.78
    if run_mode == "GPU+RAM":
        raw_tps *= 0.24
    elif run_mode == "CPU":
        raw_tps = min(18.0, (48.0 / max(0.8, weights_gb)) * 0.7)
    if fit_level == "too_tight":
        raw_tps = min(4.0, raw_tps * 0.25)
    estimated_tps = max(0.5, _round1(raw_tps))

    size_quality = min(1.0, math.log10(safe_params + 1.0) / math.log10(121.0)) * 44.0
    quant_penalty = size_quality * chosen.quality_multiplier
    speed_pts = min(26.0, (estimated_tps / 80.0) * 26.0)
    fit_pts = 23 if fit_level == "perfect" else (19 if fit_level == "good" else (10 if fit_level == "marginal" else 2))
    pop_bonus = min(7.0, math.log10(max(10, model.downloads)) * 1.05)
    fit_score = min(99, max(1, round(quant_penalty + speed_pts + fit_pts + pop_bonus)))

    vram_pct = min(200, round((required_gb / max(1.0, total_vram)) * 100)) if total_vram > 0 else 200
    m_type, m_type_label = classify_model_type(model)

    return ScoredModel(
        model=model,
        model_type=m_type,
        model_type_label=m_type_label,
        quant=chosen.id,
        fit_level=fit_level,
        fit_label=FIT_LABELS[fit_level],
        run_mode=run_mode,
        weights_gb=weights_gb,
        kv_cache_gb=kv_cache_gb,
        required_gb=required_gb,
        total_vram_gb=total_vram,
        vram_pct=vram_pct,
        estimated_tps=estimated_tps,
        fit_score=fit_score,
    )


def score_and_filter_catalog(
    models: list[CatalogModel],
    hw: HardwareProfile,
    *,
    query: str = "",
    scope: str = "all",
    model_type: str = "all",
    only_fits: bool = False,
    context_k: int = 8,
    forced_quant: str = "auto",
    sort_by: str = "fit_score",
) -> list[ScoredModel]:
    q_norm = query.strip().lower()
    results: list[ScoredModel] = []
    for m in models:
        if scope == "turkish" and not m.is_turkish_native:
            continue
        if scope == "global" and m.is_turkish_native:
            continue
        if model_type and model_type != "all":
            m_type, _ = classify_model_type(m)
            if m_type != model_type:
                continue
        if q_norm and q_norm not in m.id.lower() and q_norm not in m.name.lower() and q_norm not in m.author.lower():
            continue
        scored = evaluate_model_fit(m, hw, context_k=context_k, forced_quant=forced_quant)
        if only_fits and scored.fit_level == "too_tight":
            continue
        results.append(scored)

    if sort_by == "params":
        results.sort(key=lambda r: (r.model.params_b, r.fit_score), reverse=True)
    elif sort_by == "tps":
        results.sort(key=lambda r: (r.estimated_tps, r.fit_score), reverse=True)
    elif sort_by == "downloads":
        results.sort(key=lambda r: (r.model.downloads, r.fit_score), reverse=True)
    else:
        results.sort(key=lambda r: (r.fit_score, r.model.downloads), reverse=True)

    return results
