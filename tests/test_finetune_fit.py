from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

from finetune_fit.catalog import CatalogModel, fetch_catalog_from_site
from finetune_fit.downloader import (
    GgufFileOption,
    extract_quant_from_filename,
    resolve_ollama_tag,
    select_best_gguf_file,
)
from finetune_fit.hardware import HardwareProfile, parse_nvidia_smi_csv
from finetune_fit.scorer import classify_model_type, evaluate_model_fit, score_and_filter_catalog
from finetune_fit.web_ui import create_server


def _hw(vram_gb: float = 12.0, ram_gb: float = 32.0, unified: bool = False, bw: float = 360.0) -> HardwareProfile:
    return HardwareProfile(
        gpu_name="Test GPU",
        vendor="nvidia" if not unified else "apple",
        vram_gb=vram_gb,
        ram_gb=ram_gb,
        gpu_count=1 if vram_gb > 0 else 0,
        bandwidth_gbs=bw,
        unified=unified,
        cpu_cores=12,
        disk_free_gb=250.0,
        models_dir=".",
        ollama_available=True,
        ollama_models=["qwen2.5:7b"],
        detection_source="unit-test",
    )


def _model(
    model_id: str,
    name: str,
    params_b: float,
    is_tr: bool = False,
    pipeline_tag: str = "text-generation",
) -> CatalogModel:
    return CatalogModel(
        id=model_id,
        name=name,
        author=model_id.split("/")[0],
        params_b=params_b,
        downloads=1_000_000,
        likes=500,
        license="Apache-2.0",
        pipeline_tag=pipeline_tag,
        is_turkish_native=is_tr,
    )


class TestHardwareAndScorer(unittest.TestCase):
    def test_parse_nvidia_smi_single_and_multi_gpu(self) -> None:
        single = parse_nvidia_smi_csv("NVIDIA GeForce RTX 3060, 12288\n")
        self.assertEqual(single, ("NVIDIA GeForce RTX 3060", 12.0, 1))

        multi = parse_nvidia_smi_csv("NVIDIA GeForce RTX 3090, 24576\nNVIDIA GeForce RTX 3090, 24576\n")
        self.assertEqual(multi, ("2x NVIDIA GeForce RTX 3090", 48.0, 2))

        self.assertIsNone(parse_nvidia_smi_csv(""))

    def test_scorer_fits_and_rejects_across_vram_tiers(self) -> None:
        hw12 = _hw(vram_gb=12.0, ram_gb=16.0)
        small = evaluate_model_fit(_model("Qwen/Qwen2.5-7B-Instruct", "Qwen 2.5 7B", 7.6), hw12)
        self.assertIn(small.fit_level, ("perfect", "good"))
        self.assertEqual(small.run_mode, "GPU")
        self.assertGreater(small.estimated_tps, 20.0)

        huge = evaluate_model_fit(_model("deepseek-ai/DeepSeek-V3", "DeepSeek V3", 671.0), hw12)
        self.assertEqual(huge.fit_level, "too_tight")

        mac64 = _hw(vram_gb=64.0, ram_gb=64.0, unified=True, bw=546.0)
        mid32 = evaluate_model_fit(_model("Qwen/Qwen2.5-32B-Instruct", "Qwen 2.5 32B", 32.8), mac64)
        self.assertIn(mid32.fit_level, ("perfect", "good"))
        self.assertEqual(mid32.run_mode, "Birleşik")

        cpu_only = _hw(vram_gb=0.0, ram_gb=32.0, bw=48.0)
        small_cpu = evaluate_model_fit(_model("meta-llama/Llama-3.2-3B-Instruct", "Llama 3.2 3B", 3.2), cpu_only)
        self.assertEqual(small_cpu.run_mode, "CPU")
        self.assertEqual(small_cpu.fit_level, "marginal")

    def test_scope_filtering(self) -> None:
        hw = _hw(vram_gb=24.0, ram_gb=64.0, bw=1008.0)
        models = [
            _model("meta-llama/Llama-3.1-8B-Instruct", "Llama 3.1 8B", 8.0, is_tr=False),
            _model("ytu-ce-cosmos/Turkish-Llama-8b-DPO-v0.1", "COSMOS Llama 8B", 8.0, is_tr=True),
        ]
        self.assertEqual(len(score_and_filter_catalog(models, hw, scope="all")), 2)
        self.assertEqual(len(score_and_filter_catalog(models, hw, scope="global")), 1)
        self.assertEqual(len(score_and_filter_catalog(models, hw, scope="turkish")), 1)

    def test_model_type_classification_and_filtering(self) -> None:
        hw = _hw(vram_gb=24.0, ram_gb=64.0, bw=1008.0)
        models = [
            _model("meta-llama/Llama-3.1-8B-Instruct", "Llama 3.1 8B", 8.0),
            _model("Qwen/Qwen2.5-VL-7B-Instruct", "Qwen 2.5 VL 7B", 8.3, pipeline_tag="image-text-to-text"),
            _model("Qwen/Qwen2.5-Coder-7B-Instruct", "Qwen 2.5 Coder 7B", 7.6),
            _model("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "DeepSeek R1 7B", 7.6),
            _model("openai/whisper-large-v3", "Whisper Large v3", 1.5, pipeline_tag="automatic-speech-recognition"),
            _model("BAAI/bge-m3", "BGE M3", 0.6, pipeline_tag="feature-extraction"),
        ]
        self.assertEqual(classify_model_type(models[0]), ("text-to-text", "Text-to-Text"))
        self.assertEqual(classify_model_type(models[1]), ("image-text-to-text", "Image-Text-to-Text"))
        self.assertEqual(classify_model_type(models[2]), ("text-to-code", "Text-to-Code"))
        self.assertEqual(classify_model_type(models[3]), ("reasoning", "Reasoning"))
        self.assertEqual(classify_model_type(models[4]), ("audio-to-text", "Audio-to-Text"))
        self.assertEqual(classify_model_type(models[5]), ("embedding", "Embedding"))

        vision_only = score_and_filter_catalog(models, hw, model_type="image-text-to-text")
        self.assertEqual(len(vision_only), 1)
        self.assertEqual(vision_only[0].model_type_label, "Image-Text-to-Text")
        self.assertGreater(vision_only[0].vram_pct, 0)


class TestDownloaderHelpers(unittest.TestCase):
    def test_ollama_tag_resolution(self) -> None:
        self.assertEqual(resolve_ollama_tag("Qwen/Qwen2.5-7B-Instruct"), "qwen2.5:7b")
        self.assertEqual(resolve_ollama_tag("unsloth/Qwen3-8B-GGUF", "Q5_K_M"), "hf.co/unsloth/Qwen3-8B-GGUF:Q5_K_M")

    def test_quant_extraction_and_selection(self) -> None:
        self.assertEqual(extract_quant_from_filename("Qwen2.5-7B-Instruct-Q4_K_M.gguf"), "Q4_K_M")
        self.assertEqual(extract_quant_from_filename("model.Q8_0.gguf"), "Q8_0")
        files = [
            GgufFileOption("r/g", "m-Q2_K.gguf", 2_000_000_000, 2.0, "Q2_K", "https://example.com/2"),
            GgufFileOption("r/g", "m-Q4_K_M.gguf", 4_500_000_000, 4.5, "Q4_K_M", "https://example.com/4"),
            GgufFileOption("r/g", "m-Q8_0.gguf", 8_100_000_000, 8.1, "Q8_0", "https://example.com/8"),
        ]
        chosen = select_best_gguf_file(files, "Q4_K_M")
        self.assertIsNotNone(chosen)
        assert chosen is not None
        self.assertEqual(chosen.quant, "Q4_K_M")


class TestCatalogAndLocalWebServer(unittest.TestCase):
    def test_catalog_fetch_and_cache_merge(self) -> None:
        sample_llmfit = {
            "total": 1,
            "items": [
                {
                    "id": "Qwen/Qwen2.5-7B-Instruct",
                    "name": "Qwen 2.5 7B Instruct",
                    "author": "Alibaba Qwen",
                    "paramsB": 7.6,
                    "downloads": 4000000,
                    "likes": 3000,
                    "license": "Apache-2.0",
                    "pipelineTag": "text-generation",
                    "isTurkishNative": 0,
                }
            ],
        }
        sample_benchlm = {
            "items": [{"slug": "qwen-2-5-7b-instruct", "model": "Qwen 2.5 7B Instruct", "overallScore": 64.5, "rank": 40}]
        }
        sample_lb = {"items": []}

        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / "cache.json"

            def fake_fetch(url: str, timeout: float = 15.0):
                if "llmfit-catalog" in url:
                    return sample_llmfit
                if "benchlm" in url:
                    return sample_benchlm
                return sample_lb

            with patch("finetune_fit.catalog._fetch_json", side_effect=fake_fetch):
                models, meta = fetch_catalog_from_site("https://finetune.tr", force_refresh=True, cache_path=cache_file)
                self.assertEqual(len(models), 1)
                self.assertFalse(meta["from_cache"])
                self.assertEqual(models[0].benchlm_score, 64.5)

            cached_models, cached_meta = fetch_catalog_from_site("https://finetune.tr", force_refresh=False, cache_path=cache_file)
            self.assertEqual(len(cached_models), 1)
            self.assertTrue(cached_meta["from_cache"])

    def test_local_web_ui_status_and_models_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch("finetune_fit.web_ui.detect_hardware", return_value=_hw(12.0, 32.0)):
                with patch(
                    "finetune_fit.web_ui.fetch_catalog_from_site",
                    return_value=([_model("Qwen/Qwen2.5-7B-Instruct", "Qwen 2.5 7B", 7.6)], {"source": "https://finetune.tr"}),
                ):
                    server, _ = create_server(host="127.0.0.1", port=0, models_dir=tmp)
                    port = server.server_address[1]
                    t = threading.Thread(target=server.serve_forever, daemon=True)
                    t.start()
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status") as r1:
                            s_json = json.loads(r1.read().decode("utf-8"))
                            self.assertEqual(s_json["version"], "0.2.0")
                            self.assertEqual(s_json["hardware"]["vram_gb"], 12.0)
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/models?onlyFits=true&modelType=text-to-text") as r2:
                            m_json = json.loads(r2.read().decode("utf-8"))
                            self.assertEqual(m_json["total"], 1)
                            self.assertEqual(m_json["items"][0]["ollama_tag"], "qwen2.5:7b")
                            self.assertEqual(m_json["items"][0]["model_type_label"], "Text-to-Text")
                            self.assertGreater(m_json["items"][0]["vram_pct"], 0)
                    finally:
                        server.shutdown()
                        server.server_close()
                        t.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
