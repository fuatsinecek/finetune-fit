# finetune-fit

Açık kaynaklı (**MIT**), sıfır dış bağımlılıklı (**saf Python 3.10+**) yerel donanım uyumluluk tarayıcısı ve **Ollama / Hugging Face `.gguf`** model indiricisi. Tüm model kataloğunu, `TR-Bench v2.0` Türkçe puanlarını ve `BenchLM` küresel sıralama verilerini doğrudan [**finetune.tr**](https://finetune.tr) API'lerinden çeker.

## Özellikler

- **Gerçek Donanım Taraması:** Windows (`nvidia-smi` + `GlobalMemoryStatusEx` / WMI), macOS (`sysctl` + Apple Silicon birleşik bellek) ve Linux (`/proc/meminfo` + `nvidia-smi` / `rocm-smi`) üzerinde ekran kartı, VRAM, Sistem RAM ve boş disk alanını otomatik okur.
- **Akıllı Kuantizasyon, Model Türü & VRAM Barı:** Her model için bilgisayarınıza sığan en kaliteli kuantizasyonu (`BF16`, `Q8_0`, `Q6_K`, `Q5_K_M`, `Q4_K_M`, `IQ4_XS`, `Q3_K_M`, `Q2_K`), çalışma modunu (`GPU`, `Birleşik`, `GPU+RAM`, `CPU`), tahmini `tok/s` hızını, renkli VRAM doluluk barını ve görev türünü (`Text-to-Text`, `Image-Text-to-Text`, `Text-to-Code`, `Reasoning`, `Audio-to-Text`, `Text-to-Speech`, `Translation`, `Embedding`, `Any-to-Any`) hesaplar ve filtreler.
- **Hibrit Kullanım:**
  - **Terminal TUI (`finetune-fit`):** `↑/↓`, `/` arama, `g` küresel/Türkçe filtre, `t` model türü filtresi, `o` Ollama ile çek, `d` GGUF indir, `r` çalıştır, `w` görsel Web arayüzünü aç.
  - **Yerel Görsel Masaüstü/Web Arayüzü (`finetune-fit --ui` / `--desktop`):** Çift tıklanabilir `.exe` masaüstü penceresinde modern tablo, model türü rozetleri, canlı VRAM doluluk çubuğu, GGUF dosya seçici ve ilerleme takibi.
- **Çift İndirme Motoru:**
  - **Ollama:** Popüler modelleri yerel etikete (`qwen2.5:7b`, `llama3.1:8b`, `gemma3:12b`) veya doğrudan `hf.co/<org>/<repo>:<quant>` üzerinden çeker ve yeni terminalde `ollama run` başlatır.
  - **Doğrudan Hugging Face `.gguf`:** Hedef veya karşılık gelen `*-GGUF` deposundaki `.gguf` dosyalarını listeler, önerilen kuantizasyonu seçer ve HTTP `Range` kaldığı yerden devam etme desteğiyle `.part` → atomik indirme yapar.

## Kurulum ve Hızlı Başlangıç

### 1. Tek Tık Masaüstü Uygulaması (`finetune-fit.exe` — Kurulumsuz)
- [GitHub Releases (`v0.2.0`)](https://github.com/fuatsinecek/finetune-fit/releases) veya [**finetune.tr/#donanim**](https://finetune.tr/#donanim) üzerinden **`finetune-fit.exe`** dosyasını indirin ve çift tıklayın.
- **Python veya CMD gerektirmez**; kendi penceresinde doğrudan açılır ve kapatıldığında arka plan işlemini temiz şekilde sonlandırır.

### 2. Geliştiriciler İçin Kaynak Koddan Çalıştırma

```bash
# Doğrudan kaynak klasöründen çalıştırma (kurulum gerektirmez)
cd finetune-fit
set PYTHONPATH=src   # Windows CMD (PowerShell: $env:PYTHONPATH="src")
python -m finetune_fit --desktop # CMD penceresiz yerel masaüstü penceresi
python -m finetune_fit           # İnteraktif Terminal TUI
python -m finetune_fit --ui      # Tarayıcı Web Arayüzü (http://127.0.0.1:8765)
python -m finetune_fit --scan    # Donanım özeti + en uyumlu 20 model
python -m finetune_fit --json    # JSON çıktı

# Doğrudan GitHub üzerinden pip kurulumu
pip install git+https://github.com/fuatsinecek/finetune-fit.git

# Veya kaynak klasöründen geliştirme kurulumu
pip install -e .
finetune-fit
finetune-fit --desktop
```

## Testler

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```
