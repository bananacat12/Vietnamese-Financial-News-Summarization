# 📰 Hệ Thống Tóm Tắt Văn Bản Tài Chính Tiếng Việt

>
> Fine-tune các mô hình pretrained encoder-decoder (**ViT5** và **BARTpho**) để tóm tắt tin tức tài chính tiếng Việt, với ràng buộc bảo toàn số liệu và kiểm soát độ dài đầu ra.

---

## 📋 Mục Lục

- [Giới Thiệu](#-giới-thiệu)
- [Kiến Trúc Hệ Thống](#-kiến-trúc-hệ-thống)
- [Dataset](#-dataset)
- [Mô Hình & Fine-tuning](#-mô-hình--fine-tuning)
- [Đánh Giá](#-đánh-giá)
- [Kết Quả](#-kết-quả)
- [Cấu Trúc Thư Mục](#-cấu-trúc-thư-mục)
- [Hướng Dẫn Cài Đặt & Chạy](#-hướng-dẫn-cài-đặt--chạy)
- [Yêu Cầu Hệ Thống](#-yêu-cầu-hệ-thống)

---

## 🎯 Giới Thiệu

Dự án xây dựng hệ thống **tóm tắt tự động** cho tin tức tài chính tiếng Việt với hai ràng buộc cốt lõi:

| Ràng buộc | Yêu cầu |
|-----------|---------|
| **Bảo toàn số liệu** | Giữ nguyên 100% số liệu (%, tỷ đồng, ngày tháng, mã CK...) |
| **Kiểm soát độ dài** | Bản tóm tắt dài 20–25% so với bài gốc |

Hai mô hình pretrained tiếng Việt được fine-tune và so sánh:

| Mô hình | Kiến trúc | Tham số |
|---------|-----------|---------|
| **VietAI/vit5-base** | T5 (Encoder-Decoder) | ~223M |
| **vinai/bartpho-syllable** | BART (Encoder-Decoder) | ~396M |

Cả hai sử dụng **LoRA (PEFT)** để fine-tune hiệu quả trên Google Colab Free.

---

## 🏗️ Kiến Trúc Hệ Thống

```
┌──────────────────────────────────────────────────────────────┐
│                   PIPELINE TỔNG QUAN                         │
└──────────────────────────────────────────────────────────────┘

1. THU THẬP & LỌC DỮ LIỆU
   Kaggle Dataset (4,000+ bài)
        │
        ▼ Lọc: ≥300 từ, ≥5 số liệu tài chính
   1,000 bài chất lượng cao
        │
        ▼ Chia 80/10/10
   Train(800) / Val(100) / Test(100)

2. TẠO SUMMARY (DeepSeek API)
   Bài gốc → [Prompt Engineering] → DeepSeek-chat → Summary thô
        │
        ▼ Lọc: num_score ≥ 0.8 & ratio 20-25%
        │ Augmentation nếu chưa đủ 500
        ▼
   train_final_perfected.csv  (500 cặp)
   val_final_perfected.csv    (100 cặp)
   test_final_perfected.csv   (100 cặp)

3. FINE-TUNING (LoRA / PEFT)
   ┌────────────────┐    ┌──────────────────────┐
   │  VietAI/vit5   │    │ vinai/bartpho-syllable│
   │  target: q, v  │    │  target: q_proj,v_proj│
   └───────┬────────┘    └──────────┬───────────┘
           └──────────┬─────────────┘
                      ▼
              5 epochs, LoRA r=8

4. ĐÁNH GIÁ (100 câu test)
   ROUGE · BLEU · METEOR · BERTScore
   Number Accuracy · Length Compliance · LLM Judge
```

---

## 📊 Dataset

### Nguồn Dữ Liệu

| Thông tin | Chi tiết |
|-----------|---------|
| **Nguồn** | [Vietnamese Financial News 2015–2024](https://www.kaggle.com/datasets/tiamatt/vietnamese-financial-news-2015-2024) (Kaggle) |
| **Giai đoạn** | 08/01/2015 – 26/06/2025 |
| **Tổng bài gốc** | 4,000+ bài |
| **Sau lọc chất lượng** | 1,000 bài |

### Danh Mục Tin Tức

| Danh mục | Số bài |
|----------|--------|
| Chứng khoán | 187 |
| Doanh nghiệp | 137 |
| Đầu tư | 118 |
| Thế giới | 89 |
| Tài chính – Chứng khoán | 87 |
| Ngân hàng – Bảo hiểm | 86 |
| Tài chính | 84 |
| Bất động sản | 56 |
| Thị trường | 55 |
| Kinh tế số | 33 |

### Tiêu Chí Lọc Bài

```python
word_count   >= 300   # Đủ dài để tóm tắt 20–25%
finance_nums >= 5     # Giàu số liệu tài chính
```

Số liệu tài chính được đếm bằng regex bắt: `%`, `tỷ`, `triệu`, `nghìn tỷ`, `USD`, `điểm`, v.v.

### Thống Kê Bài Gốc

| Chỉ số | Giá trị |
|--------|---------|
| Độ dài trung bình | ~850 từ |
| Min / Max | 302 / 1,722 từ |
| Percentile 25% / 75% | 634 / 999 từ |

### Phân Chia Dữ Liệu

| Tập | Số cặp | File |
|-----|--------|------|
| **Train** | 500 | `train_final_perfected.csv` |
| **Val** | 100 | `val_final_perfected.csv` |
| **Test** | 100 | `test_final_MANUAL_CHECK_perfected.csv` |

### Quy Trình Tạo Summary

Summary được sinh bởi **DeepSeek API (`deepseek-chat`)** với prompt chuyên biệt:

```
NHIỆM VỤ: Tóm tắt bài báo tài chính.
YÊU CẦU:
1. Giữ nguyên 100% TẤT CẢ các con số, tỷ lệ %, ngày tháng, mã chứng khoán.
2. Độ dài nằm trong khoảng {target_min} đến {target_max} từ.
3. Văn phong chuyên nghiệp, khách quan.
```

Sau khi sinh, mỗi summary được lọc qua 2 tiêu chí:

| Tiêu chí | Ngưỡng |
|----------|--------|
| `num_score` (tỉ lệ số liệu giữ lại) | ≥ 0.80 |
| `ratio` (độ dài so với gốc) | 0.20 – 0.25 |

Summary không đạt được **paraphrase lại (augmentation)** cho đến khi đủ 500 cặp train.

### Chất Lượng Dataset Sau Lọc

| Tập | num_score TB | ratio TB | Đạt độ dài (20-25%) |
|-----|-------------|---------|----------------------|
| **Train** | 0.912 | 0.239 | 346 / 500 (69%) |

---

## 🤖 Mô Hình & Fine-tuning

### Cấu Hình LoRA

| Thông số | ViT5-base | BARTpho-syllable |
|----------|-----------|-----------------|
| `target_modules` | `q`, `v` | `q_proj`, `v_proj` |
| `r` (rank) | 8 | 8 |
| `lora_alpha` | 16 | 16 |
| `lora_dropout` | 0.05 | 0.05 |
| **Trainable params** | ~1.2M | ~2.36M (0.59%) |

### Hyperparameter Huấn Luyện

| Thông số | Giá trị |
|----------|---------|
| `num_train_epochs` | 5 |
| `per_device_train_batch_size` | 4 |
| `learning_rate` | 5e-4 |
| `max_source_length` | 512 tokens |
| `max_target_length` | 128 tokens |
| `fp16` | True |
| `evaluation_strategy` | epoch |

### Thư Viện

| Thư viện | Phiên bản |
|---------|-----------|
| `transformers` | 4.36.2 |
| `tokenizers` | 0.15.2 |
| `accelerate` | 0.25.0 |
| `peft` | 0.7.1 |
| `datasets` | latest |

### Kết Quả Training (BARTpho)

| Epoch | Train Loss | Val Loss | ROUGE-1 | ROUGE-L |
|-------|-----------|---------|---------|---------|
| 0 | 2.4127 | 1.6264 | 0.6037 | 0.3431 |
| 2 | 1.6876 | 1.4120 | 0.6262 | 0.3638 |
| 4 | 1.5967 | 1.3806 | 0.6282 | 0.3715 |

---

## 📏 Đánh Giá

Hệ thống được đánh giá trên 7 nhóm chỉ số:

### 1. Trùng Bề Mặt

| Metric | Mô tả |
|--------|-------|
| **ROUGE-1/2/L** | Độ khớp unigram, bigram, chuỗi con dài nhất |
| **BLEU** | Độ khớp n-gram có penalty độ dài |
| **METEOR** | ROUGE mở rộng với từ đồng nghĩa và stemming |

### 2. Ngữ Nghĩa

| Metric | Model |
|--------|-------|
| **BERTScore (F1)** | `bert-base-multilingual-cased` |

### 3. Bảo Toàn Số Liệu

```
Number Precision = số liệu đúng trong summary / tổng số liệu trong summary
Number Recall    = số liệu đúng trong summary / tổng số liệu trong bài gốc
Number F1        = harmonic mean(Precision, Recall)
```

### 4. Kiểm Soát Độ Dài

```
Length Compliance Rate = tỉ lệ bản tóm tắt có ratio nằm trong [0.20, 0.25]
```

### 5. LLM-as-Judge (DeepSeek, 20 mẫu)

Chấm điểm 1–5 trên 4 tiêu chí: Số liệu, Đầy đủ, Mạch lạc, Độ dài.

---

## 📈 Kết Quả

### Bảng So Sánh Tổng Hợp

| Metric | ViT5-LoRA | BARTpho-LoRA |
|--------|-----------|-------------|
| **ROUGE-1** | 0.664 | **0.706** |
| **ROUGE-2** | 0.423 | **0.448** |
| **ROUGE-L** | 0.359 | **0.428** |
| **BLEU** | 0.200 | **0.238** |
| **METEOR** | 0.384 | **0.430** |
| **BERTScore F1** | 0.769 | **0.777** |
| **Num Precision** | 0.855 | **0.972** |
| **Num Recall** | 0.543 | 0.533 |
| **Num F1** | 0.642 | **0.671** |
| **Length Compliance** | 0.14 | **0.29** |
| **LLM Total (1–5)** | 1.875 | **3.112** |

### Nhận Xét

- **BARTpho-LoRA vượt trội ViT5-LoRA** trên toàn bộ chỉ số, đặc biệt về LLM Judge (3.11 vs 1.88) và Number Precision (0.97 vs 0.86).
- **BARTpho bảo toàn số liệu tốt hơn**: Num Precision đạt 0.97, cho thấy gần như không tự thêm số liệu sai.
- **ViT5 có xu hướng sinh summary quá ngắn** (length_compliance chỉ 0.14 – phân bố lệch trái so với target zone 20–25%).
- **BARTpho kiểm soát độ dài tốt hơn** (0.29) dù vẫn còn dư địa cải thiện.

---

## 📁 Cấu Trúc Thư Mục

```
.
├── hệ_thống_tóm_tắt.ipynb            # Notebook chính (toàn bộ pipeline)
│
├── data/
│   ├── finance_source_1000.csv        # 1,000 bài gốc đã lọc (chưa có summary)
│   ├── train_final_perfected.csv      # 500 cặp (bài gốc + summary) dùng train
│   ├── val_final_perfected.csv        # 100 cặp dùng validation
│   └── test_final_MANUAL_CHECK_perfected.csv  # 100 cặp dùng test
│
├── models/
│   ├── vit5-lora-final/               # LoRA adapter của ViT5
│   │   ├── adapter_config.json
│   │   ├── adapter_model.safetensors
│   │   └── hparam_report.json
│   └── bartpho-lora-final/            # LoRA adapter của BARTpho
│       ├── adapter_config.json
│       ├── adapter_model.safetensors
│       └── hparam_report.json
│
└── README.md
```

---

## 🚀 Hướng Dẫn Cài Đặt & Chạy

### Bước 1: Cài Đặt Thư Viện

```bash
# Chạy riêng cell này, sau đó Runtime → Restart Runtime
pip install -q \
    transformers==4.36.2 \
    tokenizers==0.15.2 \
    accelerate==0.25.0 \
    datasets \
    peft==0.7.1 \
    evaluate \
    rouge_score \
    sentencepiece \
    openai \
    kagglehub
```

### Bước 2: Chuẩn Bị Dữ Liệu

```python
# Option A: Dùng dataset có sẵn trong repo (khuyến nghị)
# → Dùng trực tiếp các file CSV trong thư mục data/

# Option B: Tạo lại từ đầu
# 1. Chạy cell "Tải dataset" → finance_source_1000.csv
# 2. Cấu hình DeepSeek API key
# 3. Chạy cell "Tạo Summary" → train/val/test_final.csv
# 4. Chạy cell "Tinh chỉnh Summary" → *_perfected.csv
```

### Bước 3: Fine-tuning

```python
# Chạy section "Fine Tuning" trong notebook

# ViT5
results["vit5"] = run_fine_tuning(
    model_name="VietAI/vit5-base",
    output_dir="./vit5-lora",
    target_modules=["q", "v"],
)

# BARTpho
results["bartpho"] = run_fine_tuning(
    model_name="vinai/bartpho-syllable",
    output_dir="./bartpho-lora",
    target_modules=["q_proj", "v_proj"],
)
```

Thời gian ước tính trên GPU T4: ~26 phút/model.

### Bước 4: Đánh Giá

```bash
pip install -q rouge_score nltk bert_score evaluate sacrebleu
```

```python
# Chạy section "Đánh giá" → tính đầy đủ 7 nhóm metric
# Chạy section "Visualize" → sinh biểu đồ so sánh
```

### Bước 5: Load Model Đã Train

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel

base_model = AutoModelForSeq2SeqLM.from_pretrained("vinai/bartpho-syllable")
tokenizer  = AutoTokenizer.from_pretrained("vinai/bartpho-syllable")
model      = PeftModel.from_pretrained(base_model, "./bartpho-lora-final")
model.eval()
```

---

## 💻 Yêu Cầu Hệ Thống

| Thành phần | Yêu cầu |
|------------|---------|
| **GPU** | NVIDIA T4 (16GB VRAM) – Google Colab Free |
| **RAM** | ≥ 12GB |
| **Python** | 3.10+ |
| **CUDA** | 11.8+ |
| **Platform** | Google Colab (khuyến nghị) |

---

## 📄 Giấy Phép

Dự án phục vụ mục đích học thuật.

Dữ liệu tin tức tài chính thuộc về các cơ quan báo chí gốc. Dataset Kaggle được sử dụng theo điều khoản của tác giả dataset.

---

<p align="center">
  <i>Xây dựng với ❤️ để hỗ trợ tóm tắt tự động tin tức tài chính tiếng Việt</i>
</p>
