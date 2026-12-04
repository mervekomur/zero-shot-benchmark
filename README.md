# Zero-Shot Learning Benchmark (Metin, Görüntü, Tablo)

**Zero-Shot Learning** yaklaşımını üç farklı veri türünde (metin, görüntü, tablo) inceleyen deneysel benchmark çalışması.

## Klasör Yapısı

| Klasör / Dosya | İçerik | Veri Seti / Yöntem |
|---|---|---|
| [`01_text/compare_nli_vs_llm.ipynb`](01_text/compare_nli_vs_llm.ipynb) | NLI (DeBERTa, BART) vs. LLM (Qwen2.5 0.5B/1.5B) + %95 Güven Aralığı | AG News (`fancyzhx/ag_news`, N=500) |
| [`01_text/label_sensitivity.ipynb`](01_text/label_sensitivity.ipynb) | Etiket hassasiyeti ve şema ihlali (unknown) analizi | AG News (`fancyzhx/ag_news`, N=500) |
| [`01_text/compare_agnews.py`](01_text/compare_agnews.py) | Metin deneyinin tek dosyalık Python scripti | AG News |
| [`02_image/zero_shot_clip.ipynb`](02_image/zero_shot_clip.ipynb) | CLIP ile zero-shot görüntü sınıflandırma ve şablon etkisi | CIFAR-10 (`uoft-cs/cifar10`, N=200) |
| [`03_tabular/zero_shot_tabular.ipynb`](03_tabular/zero_shot_tabular.ipynb) | Öznitelik (attribute) tabanlı zero-shot sınıflandırma | Sentetik öznitelik matrisi (LogisticRegression + Kosinüs) |

---

## Deney Sonuçları

### 1. Metin Sınıflandırma (AG News, N=500, 4 Sınıf)
Soru: *Model boyutu mu daha önemli, eğitim türü mü?*

![Zero-Shot vs Few-Shot Metin Sınıflandırma Performansı](assets/accuracy_ci_n500.png)

| Model | Tür | Doğruluk | %95 Güven Aralığı |
|---|---|---|---|
| `MoritzLaurer/deberta-v3-large-zeroshot-v2.0` | NLI (Zero-shot) | **0.882** | 0.854 – 0.908 |
| `Qwen/Qwen2.5-1.5B-Instruct` | LLM (Zero-shot) | 0.734 | 0.698 – 0.770 |
| `Qwen/Qwen2.5-1.5B-Instruct` | LLM (Few-shot) | 0.730 | 0.690 – 0.768 |
| `Qwen/Qwen2.5-0.5B-Instruct` | LLM (Few-shot) | 0.720 | 0.682 – 0.758 |
| `facebook/bart-large-mnli` | NLI (Zero-shot) | 0.624 | 0.582 – 0.666 |
| `Qwen/Qwen2.5-0.5B-Instruct` | LLM (Zero-shot) | 0.596 | 0.556 – 0.638 |

### 2. Etiket Hassasiyeti ve Şema İhlali (AG News, N=500)
Etiketler `world` → `world news` ve `business` → `business and finance` şeklinde uzatıldığında:

![Etiket Hassasiyeti ve Şema İhlali](assets/label_sensitivity.png)

| Model | Eski Etiket | Yeni Etiket | Değişim | Unknown Oranı |
|---|---|---|---|---|
| `nli_deberta` | 0.882 | **0.884** | +0.002 | 0.000 |
| `qwen1.5B_zero` | 0.734 | **0.648** | -0.086 | 0.102 |
| `nli_bart` | 0.624 | **0.576** | -0.048 | 0.000 |

- Üretici LLM (`qwen1.5B_zero`), kapalı etiket listesine uymakta zorlanıp şema dışı etiketler (`video_games`, `music`, `politics`, `boxing`) üretmiştir.

### 3. Görüntü Sınıflandırma (CIFAR-10, N=200, 10 Sınıf)
Model: `openai/clip-vit-base-patch32`

![CLIP Prompt Şablonu Etkisi](assets/clip_prompt_effect.png)

| Yöntem | Doğruluk |
|---|---|
| Sade etiket (`"{}"`) | 0.87 |
| Şablonlu (`"a photo of a {}"`) | **0.91** |

### 4. Tabular / Öznitelik Tabanlı Zero-Shot
- Eğitimde görülen sınıflar (`kedi`, `kopek`, `kartal`, `balina`) üzerinden her öznitelik için ayrı sınıflandırıcı eğitildi.
- Eğitimde hiç görülmemiş sınıflarda (`penguen`, `aslan`) kosinüs benzerliği ile **1.000** doğruluk elde edildi.

---

## Kurulum
```bash
pip install -r requirements.txt
```
Not defterlerini doğrudan Google Colab (T4 GPU önerilir) üzerinde veya yerel Jupyter ortamında çalıştırabilirsiniz.
